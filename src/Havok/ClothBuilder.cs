using System.Numerics;
using System.Text.Json;
using HKLib.hk2018;
using HKLib.Serialization.hk2018.Binary;

record ClothSpec(ClothPartSpec[] Parts);
record ClothPartSpec(string Part, ClothDataSpec[] ClothDatas);
record ClothDataSpec(
    string Name,
    float[] Gravity,
    float GlobalDampingPerSecond,
    byte SubSteps,
    byte SolveIterations,
    bool TransferTranslation,
    float TransferMinSpeed,
    float TransferMaxSpeed,
    float TransferMinBlend,
    float TransferMaxBlend,
    bool AdaptConstraintStiffness,
    float[][] Positions,
    float[][] Normals,
    float[] Masses,
    float[] Radii,
    float[] Frictions,
    ushort[] FixedParticles,
    SkinVertexSpec[] SkinVertices,
    int[][] Triangles,
    uint[] CollisionMasks,
    ColliderSpec[] Colliders,
    LinkSpec[] CompressibleLinks,
    LinkSpec[] StretchLinks,
    LocalRangeSpec[] LocalRanges,
    BendSpec[] BendLinks,
    BoneOutputSpec[] BoneOutputs
);
record SkinVertexSpec(int[] Bones, float[] Weights);
record ColliderSpec(
    string Name,
    string Type,
    int Bone,
    float[] A,
    float[] B,
    float RadiusA,
    float RadiusB
);
record LinkSpec(ushort A, ushort B, float RestLength, float CompressionRatio, float Stiffness);
record LocalRangeSpec(ushort Particle, ushort RefVertex, float MaxDistance, bool ApplyNormal, float MinNormal, float MaxNormal, float Stiffness);
record BendSpec(ushort A, ushort B, ushort C, ushort D, float Stiffness);
record BoneOutputSpec(int Bone, int Triangle);

static class ClothBuilder
{
    static void Require(bool ok, string msg)
    {
        if (!ok) throw new InvalidDataException(msg);
    }

    static Vector3 V3(float[] a)
    {
        Require(a != null && a.Length == 3 && a.All(float.IsFinite), "Invalid vec3");
        return new Vector3(a[0], a[1], a[2]);
    }

    static Vector3 SafeNormalize(Vector3 v, Vector3 fallback)
    {
        float len = v.Length();
        return len > 1e-6f ? v / len : fallback;
    }

    static hkPackedVector3 PackVec3(Vector3 v, bool isNormal = false)
    {
        Require(float.IsFinite(v.X) && float.IsFinite(v.Y) && float.IsFinite(v.Z), "Non-finite vector in PackVec3");
        short expShort;
        if (isNormal)
        {
            expShort = 0x3000; // scale = 2^-15, covers [-0.99997, 0.99997]
        }
        else
        {
            float m = MathF.Max(MathF.Abs(v.X), MathF.Max(MathF.Abs(v.Y), MathF.Abs(v.Z)));
            expShort = 0x3000;
            while (expShort < 0x3500)
            {
                float sTest = BitConverter.Int32BitsToSingle(((int)expShort) << 16) * 65536f;
                if (m <= 32766f * sTest) break;
                expShort = (short)(expShort + 0x0080);
            }
        }
        float scale = BitConverter.Int32BitsToSingle(((int)expShort) << 16) * 65536f;
        short Q(float c) => (short)Math.Clamp((int)MathF.Round(c / scale), -32767, 32767);
        var pv = new hkPackedVector3();
        pv.m_values[0] = Q(v.X);
        pv.m_values[1] = Q(v.Y);
        pv.m_values[2] = Q(v.Z);
        pv.m_values[3] = expShort;
        return pv;
    }

    static Vector3 UnpackVec3(hkPackedVector3 pv)
    {
        float s = BitConverter.Int32BitsToSingle(((int)pv.m_values[3]) << 16) * 65536f;
        return new Vector3(pv.m_values[0] * s, pv.m_values[1] * s, pv.m_values[2] * s);
    }

    static hclBufferDefinition MakeBuffer(string name, int type, int numVerts, int numTris)
    {
        bool scratch = type == 6;
        hclBufferDefinition b = scratch ? new hclScratchBufferDefinition { m_storeNormals = true } : new hclBufferDefinition();
        b.m_name = name;
        b.m_type = type;
        b.m_subType = 0;
        b.m_numVertices = (uint)numVerts;
        b.m_numTriangles = scratch ? 0u : (uint)numTris;
        var layout = b.m_bufferLayout;
        layout.m_numSlots = 2;
        layout.m_triangleFormat = scratch
            ? hclBufferLayout.TriangleFormat.TF_OTHER
            : hclBufferLayout.TriangleFormat.TF_THREE_INT16S;
        layout.m_elementsLayout[0] = new()
        {
            m_slotId = 0,
            m_slotStart = 0,
            m_vectorSize = 16,
            m_vectorConversion = hclRuntimeConversionInfo.VectorConversion.VC_FLOAT4
        };
        layout.m_elementsLayout[1] = new()
        {
            m_slotId = 1,
            m_slotStart = 0,
            m_vectorSize = 16,
            m_vectorConversion = hclRuntimeConversionInfo.VectorConversion.VC_FLOAT4
        };
        for (int i = 2; i < 4; i++)
        {
            layout.m_elementsLayout[i] = new()
            {
                m_slotId = 0,
                m_slotStart = 0,
                m_vectorSize = 0,
                m_vectorConversion = hclRuntimeConversionInfo.VectorConversion.VC_NONE
            };
        }
        layout.m_slots[0] = new() { m_stride = 16, m_flags = hclBufferLayout.SlotFlags.SF_16BYTE_ALIGNED_START };
        layout.m_slots[1] = new() { m_stride = 16, m_flags = hclBufferLayout.SlotFlags.SF_16BYTE_ALIGNED_START };
        layout.m_slots[2] = new() { m_stride = 0, m_flags = hclBufferLayout.SlotFlags.SF_NO_ALIGNED_START };
        layout.m_slots[3] = new() { m_stride = 0, m_flags = hclBufferLayout.SlotFlags.SF_NO_ALIGNED_START };
        return b;
    }

    static hclClothState.BufferAccess Access(uint buffer, byte posFlags, byte normFlags, bool tris = false)
    {
        var r = new hclClothState.BufferAccess { m_bufferIndex = buffer, m_shadowBufferIndex = buffer };
        r.m_bufferUsage.m_perComponentFlags[0] = posFlags;
        r.m_bufferUsage.m_perComponentFlags[1] = normFlags;
        r.m_bufferUsage.m_trianglesRead = tris;
        return r;
    }

    static hkBitField MakeBitField(int totalBones, IEnumerable<int> setBones)
    {
        var words = new uint[(totalBones + 31) / 32];
        foreach (int bi in setBones)
        {
            Require(bi >= 0 && bi < totalBones, $"Bone index out of range: {bi}");
            words[bi / 32] |= 1u << (bi % 32);
        }
        return new() { m_storage = new() { m_numBits = totalBones, m_words = [.. words] } };
    }

    static hclClothState.TransformSetAccess TrackSet(int totalBones, IReadOnlyCollection<int> read, IReadOnlyCollection<int> written)
    {
        byte flags = 0;
        if (read.Count > 0) flags |= 1 | 8; // READ | READ_BEFORE_WRITE
        if (written.Count > 0) flags |= 2;  // WRITE
        var access = new hclClothState.TransformSetAccess { m_transformSetIndex = 0 };
        var usage = access.m_transformSetUsage;
        usage.m_perComponentFlags[0] = flags;
        for (int i = 0; i < 2; i++)
        {
            usage.m_perComponentTransformTrackers.Add(new()
            {
                m_read = MakeBitField(totalBones, i == 0 ? read : []),
                m_readBeforeWrite = MakeBitField(totalBones, i == 0 ? read : []),
                m_written = MakeBitField(totalBones, i == 0 ? written : [])
            });
        }
        return access;
    }

    static hclShape BuildShape(ColliderSpec c)
    {
        var a = V3(c.A);
        var b = V3(c.B);
        switch (c.Type)
        {
            case "sphere":
                Require(c.RadiusA > 0f, $"Sphere radius must be positive: {c.Name}");
                return new hclSphereShape { m_sphere = new() { m_pos = new Vector4(a, c.RadiusA) } };
            case "capsule":
            {
                var dir = b - a;
                float lenSq = dir.LengthSquared();
                Require(lenSq > 1e-8f && c.RadiusA > 0f, $"Degenerate capsule: {c.Name}");
                return new hclCapsuleShape
                {
                    m_start = new Vector4(a, 0f),
                    m_end = new Vector4(b, 0f),
                    m_dir = new Vector4(dir, 0f),
                    m_radius = c.RadiusA,
                    m_capLenSqrdInv = 1f / lenSq
                };
            }
            case "tapered":
            {
                Vector3 small = a, big = b;
                float rSmall = c.RadiusA, rBig = c.RadiusB;
                if (rSmall > rBig)
                {
                    (small, big) = (big, small);
                    (rSmall, rBig) = (rBig, rSmall);
                }
                Require(rSmall > 0f && rBig >= rSmall, $"Invalid tapered radii: {c.Name}");
                var lVec = big - small;
                float l = lVec.Length();
                Require(l > 1e-4f, $"Degenerate tapered capsule: {c.Name}");
                float dr = rBig - rSmall;
                if (dr < 1e-4f)
                {
                    return new hclCapsuleShape
                    {
                        m_start = new Vector4(small, 0f),
                        m_end = new Vector4(big, 0f),
                        m_dir = new Vector4(lVec, 0f),
                        m_radius = rSmall,
                        m_capLenSqrdInv = 1f / (l * l)
                    };
                }
                Require(dr < l * 0.99f, $"Tapered cone too steep: {c.Name}");
                var coneAxis = lVec / l;
                float sinT = dr / l;
                float cosT = MathF.Sqrt(MathF.Max(1e-6f, 1f - sinT * sinT));
                float tanT = sinT / cosT;
                float d = rSmall / sinT;
                var apex = small - coneAxis * d;
                return new hclTaperedCapsuleShape
                {
                    m_small = new Vector4(small, 0f),
                    m_big = new Vector4(big, 0f),
                    m_coneApex = new Vector4(apex, 0f),
                    m_coneAxis = new Vector4(coneAxis, 0f),
                    // Havok stores broadcasted scalar magnitudes in these Vector4 fields.
                    m_lVec = new Vector4(l),
                    m_dVec = new Vector4(d),
                    m_tanThetaVecNeg = new Vector4(-tanT),
                    m_smallRadius = rSmall,
                    m_bigRadius = rBig,
                    m_l = l,
                    m_d = d,
                    m_cosTheta = cosT,
                    m_sinTheta = sinT,
                    m_tanTheta = tanT,
                    m_tanThetaSqr = tanT * tanT
                };
            }
            default:
                throw new InvalidDataException($"Unknown collider type '{c.Type}' on {c.Name}");
        }
    }

    static bool InvertDouble(Matrix4x4 m, out Matrix4x4 inv)
    {
        double[,] a = new double[4, 4]
        {
            { m.M11, m.M12, m.M13, m.M14 },
            { m.M21, m.M22, m.M23, m.M24 },
            { m.M31, m.M32, m.M33, m.M34 },
            { m.M41, m.M42, m.M43, m.M44 }
        };
        double[,] r = new double[4, 4];
        for (int i = 0; i < 4; i++) r[i, i] = 1.0;
        for (int col = 0; col < 4; col++)
        {
            int piv = col;
            double best = Math.Abs(a[col, col]);
            for (int row = col + 1; row < 4; row++)
            {
                double v = Math.Abs(a[row, col]);
                if (v > best) { best = v; piv = row; }
            }
            if (best < 1e-12) { inv = Matrix4x4.Identity; return false; }
            if (piv != col)
            {
                for (int k = 0; k < 4; k++)
                {
                    (a[col, k], a[piv, k]) = (a[piv, k], a[col, k]);
                    (r[col, k], r[piv, k]) = (r[piv, k], r[col, k]);
                }
            }
            double diag = a[col, col];
            for (int k = 0; k < 4; k++) { a[col, k] /= diag; r[col, k] /= diag; }
            for (int row = 0; row < 4; row++)
            {
                if (row == col) continue;
                double f = a[row, col];
                for (int k = 0; k < 4; k++) { a[row, k] -= f * a[col, k]; r[row, k] -= f * r[col, k]; }
            }
        }
        inv = new Matrix4x4(
            (float)r[0, 0], (float)r[0, 1], (float)r[0, 2], (float)r[0, 3],
            (float)r[1, 0], (float)r[1, 1], (float)r[1, 2], (float)r[1, 3],
            (float)r[2, 0], (float)r[2, 1], (float)r[2, 2], (float)r[2, 3],
            (float)r[3, 0], (float)r[3, 1], (float)r[3, 2], (float)r[3, 3]
        );
        return float.IsFinite(inv.M11) && float.IsFinite(inv.M41);
    }

    static Matrix4x4 TriangleFrame(Vector3 a, Vector3 b, Vector3 c)
    {
        var ctr = (a + b + c) / 3f;
        var x = a - ctr;
        var y = b - ctr;
        var z = Vector3.Cross(x, y);
        return new Matrix4x4(
            x.X, x.Y, x.Z, 0f,
            y.X, y.Y, y.Z, 0f,
            z.X, z.Y, z.Z, 0f,
            ctr.X, ctr.Y, ctr.Z, 1f);
    }

    static (hclClothData Data, List<hclCollidable> Collidables) BuildClothData(
        ClothDataSpec spec,
        hkaSkeleton skel,
        List<Matrix4x4> world)
    {
        int nBones = world.Count;
        int nP = spec.Positions.Length;
        int nT = spec.Triangles.Length;
        Require(nP >= 3 && nT >= 1 && spec.Normals.Length == nP && spec.Masses.Length == nP &&
                spec.Radii.Length == nP && spec.Frictions.Length == nP &&
                spec.SkinVertices.Length == nP && spec.CollisionMasks.Length == nP,
            $"Array length mismatch in {spec.Name}");
        Require(spec.Colliders.Length <= 32, $"Too many colliders ({spec.Colliders.Length}) in {spec.Name}");
        Require(spec.FixedParticles.Length >= 1 && spec.BoneOutputs.Length >= 1, $"Need fixed particles and bone outputs in {spec.Name}");

        var positions = spec.Positions.Select(V3).ToArray();
        var normals = spec.Normals.Select(n => SafeNormalize(V3(n), Vector3.UnitZ)).ToArray();
        var fixedSet = spec.FixedParticles.Select(x => (int)x).ToHashSet();
        var fixedSorted = spec.FixedParticles.Distinct().OrderBy(x => x).ToList();
        Require(fixedSorted.All(i => i < nP), $"Fixed particle out of range in {spec.Name}");

        // Validate and flatten triangles.
        var triIndices = new List<ushort>(nT * 3);
        foreach (var tri in spec.Triangles)
        {
            Require(tri.Length == 3 && tri.All(v => v >= 0 && v < nP), $"Invalid triangle in {spec.Name}");
            Require(tri[0] != tri[1] && tri[1] != tri[2] && tri[2] != tri[0], $"Degenerate triangle indices in {spec.Name}");
            triIndices.Add((ushort)tri[0]);
            triIndices.Add((ushort)tri[1]);
            triIndices.Add((ushort)tri[2]);
        }
        var triFlips = new byte[(nT + 7) / 8];

        // Build scratch buffer (1:1 with particles, padded to multiple of 16 for SIMD skin blocks).
        int nvScratch = ((nP + 15) / 16) * 16;
        var subsetList = new List<ushort>();
        var subsetMap = new Dictionary<int, int>();
        var invBinds = new List<Matrix4x4>();
        int LocalBone(int boneIdx)
        {
            Require(boneIdx >= 0 && boneIdx < nBones, $"Skin bone out of range in {spec.Name}: {boneIdx}");
            if (!subsetMap.TryGetValue(boneIdx, out int loc))
            {
                loc = subsetList.Count;
                subsetMap[boneIdx] = loc;
                subsetList.Add((ushort)boneIdx);
                Require(InvertDouble(world[boneIdx], out var ib), $"Singular bone {boneIdx}");
                invBinds.Add(ib);
            }
            return loc;
        }

        // Group scratch vertices into 1-blend (ctrl=3) and 2-blend (ctrl=2) 16-lane blocks.
        var oneVerts = new List<(int V, int LB)>();
        var twoVerts = new List<(int V, int LB0, byte W0, int LB1, byte W1)>();
        for (int v = 0; v < nvScratch; v++)
        {
            int src = v < nP ? v : nP - 1;
            var sv = spec.SkinVertices[src];
            Require(sv.Bones.Length >= 1 && sv.Bones.Length == sv.Weights.Length && sv.Bones.Length <= 2,
                $"SkinVertex {src} in {spec.Name} must have 1 or 2 influences");
            if (sv.Bones.Length == 1 || sv.Weights[1] <= 1e-5f)
            {
                oneVerts.Add((v, LocalBone(sv.Bones[0])));
            }
            else
            {
                float sum = sv.Weights[0] + sv.Weights[1];
                Require(sum > 1e-5f, $"Zero skin weights on {src} in {spec.Name}");
                int w0i = Math.Clamp((int)MathF.Round(255f * sv.Weights[0] / sum), 1, 254);
                int w1i = 255 - w0i;
                twoVerts.Add((v, LocalBone(sv.Bones[0]), (byte)w0i, LocalBone(sv.Bones[1]), (byte)w1i));
            }
        }
        var deformer = new hclObjectSpaceDeformer
        {
            m_startVertexIndex = 0,
            m_endVertexIndex = (ushort)(nvScratch - 1),
            m_partialWrite = false
        };
        var localPNs = new List<hclObjectSpaceDeformer.LocalBlockPN>();
        Vector3 POf(int v) => positions[v < nP ? v : nP - 1];
        Vector3 NOf(int v) => normals[v < nP ? v : nP - 1];

        for (int i = 0; i < oneVerts.Count; i += 16)
        {
            var blk = new hclObjectSpaceDeformer.OneBlendEntryBlock();
            var lp = new hclObjectSpaceDeformer.LocalBlockPN();
            for (int lane = 0; lane < 16; lane++)
            {
                var item = i + lane < oneVerts.Count ? oneVerts[i + lane] : oneVerts[^1];
                blk.m_vertexIndices[lane] = (ushort)item.V;
                blk.m_boneIndices[lane] = (ushort)item.LB;
                lp.m_localPosition[lane] = PackVec3(POf(item.V), false);
                lp.m_localNormal[lane] = PackVec3(NOf(item.V), true);
            }
            deformer.m_oneBlendEntries.Add(blk);
            deformer.m_controlBytes.Add(3);
            localPNs.Add(lp);
        }
        for (int i = 0; i < twoVerts.Count; i += 16)
        {
            var blk = new hclObjectSpaceDeformer.TwoBlendEntryBlock();
            var lp = new hclObjectSpaceDeformer.LocalBlockPN();
            for (int lane = 0; lane < 16; lane++)
            {
                var item = i + lane < twoVerts.Count ? twoVerts[i + lane] : twoVerts[^1];
                blk.m_vertexIndices[lane] = (ushort)item.V;
                blk.m_boneIndices[lane * 2] = (ushort)item.LB0;
                blk.m_boneIndices[lane * 2 + 1] = (ushort)item.LB1;
                blk.m_boneWeights[lane * 2] = item.W0;
                blk.m_boneWeights[lane * 2 + 1] = item.W1;
                lp.m_localPosition[lane] = PackVec3(POf(item.V), false);
                lp.m_localNormal[lane] = PackVec3(NOf(item.V), true);
            }
            deformer.m_twoBlendEntries.Add(blk);
            deformer.m_controlBytes.Add(2);
            localPNs.Add(lp);
        }

        // Verify packed vertex roundtrip error.
        float maxPackErr = 0f;
        int chk1 = 0, chk2 = 0;
        for (int bi = 0; bi < deformer.m_controlBytes.Count; bi++)
        {
            byte cb = deformer.m_controlBytes[bi];
            var lp = localPNs[bi];
            for (int lane = 0; lane < 16; lane++)
            {
                int v = cb == 3 ? deformer.m_oneBlendEntries[chk1].m_vertexIndices[lane]
                                : deformer.m_twoBlendEntries[chk2].m_vertexIndices[lane];
                float err = (UnpackVec3(lp.m_localPosition[lane]) - POf(v)).Length();
                if (err > maxPackErr) maxPackErr = err;
            }
            if (cb == 3) chk1++; else chk2++;
        }
        Require(maxPackErr < 5e-4f, $"hkPackedVector3 rounding too large ({maxPackErr}) in {spec.Name}");

        // Build hclSimClothData.
        float totalMass = 0f;
        var particleDatas = new List<hclSimClothData.ParticleData>(nP);
        for (int i = 0; i < nP; i++)
        {
            bool isFixed = fixedSet.Contains(i);
            float m = spec.Masses[i];
            Require(m > 0f && float.IsFinite(m), $"Invalid mass on {spec.Name}[{i}]");
            totalMass += m;
            particleDatas.Add(new()
            {
                m_mass = m,
                m_invMass = isFixed ? 0f : 1f / m,
                m_radius = spec.Radii[i],
                m_friction = spec.Frictions[i]
            });
        }
        var sc = new hclSimClothData
        {
            m_name = spec.Name + " SimCloth",
            m_doNormals = true,
            m_totalMass = totalMass,
            m_particleDatas = particleDatas,
            m_fixedParticles = fixedSorted,
            m_simOpIds = [2],
            m_maxParticleRadius = spec.Radii.Max(),
            m_staticCollisionMasks = [.. spec.CollisionMasks],
            m_perParticlePinchDetectionEnabledFlags = Enumerable.Repeat(false, nP).ToList(),
            m_pinchDetectionEnabled = false,
            m_triangleIndices = triIndices,
            m_triangleFlips = [.. triFlips],
            m_transferMotionEnabled = spec.TransferTranslation,
            m_transferMotionData = new()
            {
                m_transformSetIndex = 0,
                m_transformIndex = 0,
                m_transferTranslationMotion = spec.TransferTranslation,
                m_minTranslationSpeed = spec.TransferMinSpeed,
                m_maxTranslationSpeed = spec.TransferMaxSpeed,
                m_minTranslationBlend = spec.TransferMinBlend,
                m_maxTranslationBlend = spec.TransferMaxBlend,
                m_transferRotationMotion = false,
                m_minRotationSpeed = 0f,
                m_maxRotationSpeed = 0f,
                m_minRotationBlend = 0f,
                m_maxRotationBlend = 1f
            },
            m_landscapeCollisionEnabled = false,
            m_landscapeCollisionData = new()
            {
                m_landscapeRadius = 0.05f,
                m_stuckParticlesStretchFactorSq = 9f,
                m_collisionTolerance = 0.2f,
                m_enableStuckParticleDetection = false
            },
            m_simClothPoses =
            [
                new()
                {
                    m_name = "DefaultClothPose",
                    m_positions = positions.Select(p => new Vector4(p, 1f)).ToList()
                }
            ]
        };
        sc.m_simulationInfo.m_gravity = new Vector4(V3(spec.Gravity), 0f);
        sc.m_simulationInfo.m_globalDampingPerSecond = Math.Clamp(spec.GlobalDampingPerSecond, 0f, 0.9999f);

        // Collidables + collidableTransformMap (model-space shapes, offset = Inverse(BoneBindWorld)).
        var colBones = new List<int>();
        var colObjects = new List<hclCollidable>();
        sc.m_collidableTransformMap = new() { m_transformSetIndex = spec.Colliders.Length > 0 ? 0 : -1 };
        foreach (var c in spec.Colliders)
        {
            Require(c.Bone >= 0 && c.Bone < nBones, $"Collider bone out of range: {c.Name}");
            Require(InvertDouble(world[c.Bone], out var invW), $"Singular collider bone {c.Bone}");
            var col = new hclCollidable
            {
                m_name = c.Name,
                m_enabled = true,
                m_transform = Matrix4x4.Identity,
                m_shape = BuildShape(c),
                m_pinchDetectionRadius = 0.01f,
                m_pinchDetectionPriority = 0,
                m_pinchDetectionEnabled = false,
                m_virtualCollisionPointCollisionEnabled = false
            };
            sc.m_perInstanceCollidables.Add(col);
            sc.m_collidableTransformMap.m_transformIndices.Add((uint)c.Bone);
            sc.m_collidableTransformMap.m_offsets.Add(invW);
            sc.m_collidablePinchingDatas.Add(new()
            {
                m_pinchDetectionEnabled = false,
                m_pinchDetectionPriority = 0,
                m_pinchDetectionRadius = 0.01f
            });
            colBones.Add(c.Bone);
            colObjects.Add(col);
        }

        // 4 constraint sets matching bd_m_7271:
        // [0] CompressibleLink, [1] StretchLink, [2] LocalRange, [3] BendStiffness.
        var compSet = new hclCompressibleLinkConstraintSet { m_name = "StandardLinks" };
        foreach (var l in spec.CompressibleLinks)
        {
            Require(l.A < nP && l.B < nP && l.RestLength > 1e-5f, $"Invalid comp link in {spec.Name}");
            compSet.m_links.Add(new()
            {
                m_particleA = l.A,
                m_particleB = l.B,
                m_restLength = l.RestLength,
                m_compressionLength = l.RestLength * Math.Clamp(l.CompressionRatio, 0.1f, 1.0f),
                m_stiffness = Math.Clamp(l.Stiffness, 0.001f, 1.0f)
            });
        }
        var stretchSet = new hclStretchLinkConstraintSet { m_name = "StretchLinks" };
        foreach (var l in spec.StretchLinks)
        {
            Require(l.A < nP && l.B < nP && l.RestLength > 1e-5f, $"Invalid stretch link in {spec.Name}");
            stretchSet.m_links.Add(new()
            {
                m_particleA = l.A,
                m_particleB = l.B,
                m_restLength = l.RestLength,
                m_stiffness = Math.Clamp(l.Stiffness, 0.01f, 1.0f)
            });
        }
        var rangeSet = new hclLocalRangeConstraintSet
        {
            m_name = "LocalRange",
            m_referenceMeshBufferIdx = 0,
            m_stiffness = 1f,
            m_shapeType = hclLocalRangeConstraintSet.ShapeType.SHAPE_SPHERE,
            m_applyNormalComponent = spec.LocalRanges.Any(x => x.ApplyNormal)
        };
        foreach (var lr in spec.LocalRanges)
        {
            Require(lr.Particle < nP && lr.RefVertex < nvScratch, $"Invalid local range in {spec.Name}");
            rangeSet.m_localConstraints.Add(new()
            {
                m_particleIndex = lr.Particle,
                m_referenceVertex = lr.RefVertex,
                m_maximumDistance = Math.Max(0f, lr.MaxDistance),
                m_minNormalDistance = lr.ApplyNormal ? lr.MinNormal : -float.MaxValue,
                m_maxNormalDistance = lr.ApplyNormal && lr.MaxNormal < 1e9f ? lr.MaxNormal : float.MaxValue
            });
        }
        var bendSet = new hclBendStiffnessConstraintSet
        {
            m_name = "BendStiffness Constraint",
            m_useRestPoseConfig = true,
            m_clampBendStiffness = true
        };
        float maxH2 = 1e-6f;
        foreach (var bl in spec.BendLinks)
        {
            Require(bl.A < nP && bl.B < nP && bl.C < nP && bl.D < nP, $"Invalid bend link in {spec.Name}");
            var pA = positions[bl.A];
            var pB = positions[bl.B];
            var pC = positions[bl.C];
            var pD = positions[bl.D];
            var cdVec = pD - pC;
            float cd2 = cdVec.LengthSquared();
            if (cd2 < 1e-8f) continue;
            float cdLen = MathF.Sqrt(cd2);
            float tA = Vector3.Dot(pA - pC, cdVec) / cd2;
            float tB = Vector3.Dot(pB - pC, cdVec) / cd2;
            float eA = (pA - (pC + tA * cdVec)).Length();
            float eB = (pB - (pC + tB * cdVec)).Length();
            if (eA < 1e-5f || eB < 1e-5f) continue;
            float wA = eB / (eA + eB);
            float wB = eA / (eA + eB);
            float wC = -(wA * (1f - tA) + wB * (1f - tB));
            float wD = -(wA * tA + wB * tB);
            var n1 = Vector3.Cross(pA - pC, cdVec);
            var n2 = Vector3.Cross(cdVec, pB - pC);
            var nSum = n1 + n2;
            float nSumLen = nSum.Length();
            if (nSumLen < 1e-8f) continue;
            var nAvg = nSum / nSumLen;
            var cv = wA * pA + wB * pB + wC * pC + wD * pD;
            float restCurv = Vector3.Dot(cv, nAvg) / (eA * eB);
            if (!float.IsFinite(restCurv)) continue;
            // Guard extreme curved-cuff hinges (matches shipped bd_m_7271 range [-3.3, 1.8]).
            restCurv = Math.Clamp(restCurv, -4.0f, 4.0f);
            float maxEdgeA = MathF.Max(cdLen, MathF.Max((pA - pC).Length(), (pA - pD).Length()));
            float maxEdgeB = MathF.Max(cdLen, MathF.Max((pB - pC).Length(), (pB - pD).Length()));
            float hA = n1.Length() / maxEdgeA;
            float hB = n2.Length() / maxEdgeB;
            maxH2 = MathF.Max(maxH2, MathF.Max(hA * hA, hB * hB));
            bendSet.m_links.Add(new()
            {
                m_particleA = bl.A,
                m_particleB = bl.B,
                m_particleC = bl.C,
                m_particleD = bl.D,
                m_weightA = wA,
                m_weightB = wB,
                m_weightC = wC,
                m_weightD = wD,
                // Havok stores bend stiffness negated (verified on bd_m_7271 & bd_m_7801).
                m_bendStiffness = -MathF.Abs(bl.Stiffness),
                m_restCurvature = restCurv
            });
        }
        bendSet.m_maxRestPoseHeightSq = maxH2;

        // Build constraint execution order (omit empty sets).
        var exec = new List<int>();
        // Keep indices [0]=comp, [1]=stretch, [2]=range, [3]=bend.
        // Execute LocalRange LAST (matching vanilla bd_m_5050 [-1,1,0,3,2,4]) so Comp/Bend/Stretch
        // never override layered minNormal/maxNormal separation between ribbons and skirt!
        sc.m_staticConstraintSets.Add(compSet);
        sc.m_staticConstraintSets.Add(stretchSet);
        sc.m_staticConstraintSets.Add(rangeSet);
        sc.m_staticConstraintSets.Add(bendSet);
        if (compSet.m_links.Count > 0) exec.Add(0);
        if (bendSet.m_links.Count > 0) exec.Add(3);
        if (stretchSet.m_links.Count > 0) exec.Add(1);
        if (rangeSet.m_localConstraints.Count > 0) exec.Add(2);
        exec.Add(-1);

        // Build SimpleMeshBoneDeformOperator with double-precision inverse triangle frames.
        var pairs = new List<hclSimpleMeshBoneDeformOperator.TriangleBonePair>();
        var localBoneTransforms = new List<Matrix4x4>();
        var writtenBones = new List<int>();
        var seenOutBones = new HashSet<int>();
        double maxFrameErr = 0.0;
        foreach (var bo in spec.BoneOutputs)
        {
            Require(bo.Bone > 0 && bo.Bone < 1024 && bo.Bone < nBones, $"Output bone out of range: {bo.Bone}");
            Require(seenOutBones.Add(bo.Bone), $"Duplicate output bone {skel.m_bones[bo.Bone].m_name} in {spec.Name}");
            Require(bo.Triangle >= 0 && bo.Triangle < nT, $"Output triangle out of range: {bo.Triangle}");
            var t = spec.Triangles[bo.Triangle];
            var tf = TriangleFrame(positions[t[0]], positions[t[1]], positions[t[2]]);
            Require(InvertDouble(tf, out var invTf), $"Degenerate output triangle {bo.Triangle} for {skel.m_bones[bo.Bone].m_name} in {spec.Name}");
            var loc = world[bo.Bone] * invTf;
            var check = loc * tf;
            double posErr = (check.Translation - world[bo.Bone].Translation).Length();
            if (posErr > maxFrameErr) maxFrameErr = posErr;
            pairs.Add(new()
            {
                m_boneOffset = checked((ushort)(bo.Bone * 64)),
                m_triangleOffset = checked((ushort)(bo.Triangle * 6))
            });
            localBoneTransforms.Add(loc);
            writtenBones.Add(bo.Bone);
        }
        Require(maxFrameErr < 1e-3, $"Poorly conditioned triangle frame in {spec.Name}: err={maxFrameErr}");

        var skinBones = subsetList.Select(x => (int)x).ToList();
        var simReadBones = colBones.Distinct().ToList();
        var allReadBones = skinBones.Union(simReadBones).Distinct().ToList();

        var movePairs = fixedSorted.Select(p => new hclMoveParticlesOperator.VertexParticlePair
        {
            m_vertexIndex = p,
            m_particleIndex = p
        }).ToList();

        var ops = new List<hclOperator>
        {
            new hclObjectSpaceSkinPNOperator
            {
                m_name = "Skin Sim",
                m_operatorID = 0,
                m_transformSetIndex = 0,
                m_outputBufferIndex = 0,
                m_transformSubset = subsetList,
                m_boneFromSkinMeshTransforms = invBinds,
                m_usedBuffers = [Access(0, 6, 6)],
                m_usedTransformSets = [TrackSet(nBones, skinBones, [])],
                m_objectSpaceDeformer = deformer,
                m_localPNs = localPNs
            },
            new hclMoveParticlesOperator
            {
                m_name = "MoveFixed",
                m_operatorID = 1,
                m_simClothIndex = 0,
                m_refBufferIdx = 0,
                m_usedBuffers = [Access(0, 1, 0), Access(1, 2, 0)],
                m_vertexParticlePairs = movePairs
            },
            new hclSimulateOperator
            {
                m_name = "Simulate",
                m_operatorID = 2,
                m_simClothIndex = 0,
                m_usedBuffers = [Access(0, 1, 0), Access(1, 15, 6)],
                m_usedTransformSets = simReadBones.Count > 0 ? [TrackSet(nBones, simReadBones, [])] : [],
                m_simulateOpConfigs =
                [
                    new()
                    {
                        m_name = "Default Config",
                        m_constraintExecution = exec,
                        m_subSteps = Math.Max((byte)1, spec.SubSteps),
                        m_numberOfSolveIterations = Math.Max((byte)1, spec.SolveIterations),
                        m_useAllInstanceCollidables = true,
                        m_adaptConstraintStiffness = spec.AdaptConstraintStiffness
                    }
                ]
            },
            new hclSimpleMeshBoneDeformOperator
            {
                m_name = "BoneDeform_" + spec.Name,
                m_operatorID = 3,
                m_inputBufferIdx = 1,
                m_outputTransformSetIdx = 0,
                m_usedBuffers = [Access(1, 1, 0, true)],
                m_usedTransformSets = [TrackSet(nBones, [], writtenBones)],
                m_triangleBonePairs = pairs,
                m_localBoneTransforms = localBoneTransforms
            }
        };

        var graph = new hclStateDependencyGraph
        {
            m_multiThreadable = false,
            m_rootBranchIds = [0],
            m_branches =
            [
                new()
                {
                    m_branchId = 0,
                    m_stateOperatorIndices = [0, 1, 2, 3],
                    m_parentBranches = [],
                    m_childBranches = []
                }
            ],
            m_children = [[1], [2], [3], []],
            m_parents = [[], [0], [1], [2]]
        };

        var data = new hclClothData
        {
            m_name = spec.Name,
            m_targetPlatform = hclClothData.Platform.HCL_PLATFORM_X64,
            m_transformSetDefinitions = [new() { m_name = "Master", m_type = 1, m_numTransforms = (uint)nBones }],
            m_bufferDefinitions =
            [
                MakeBuffer(spec.Name + "_Scratch", 6, nvScratch, 0),
                MakeBuffer(spec.Name + "_Sim", 1, nP, nT)
            ],
            m_simClothDatas = [sc],
            m_operators = ops,
            m_clothStateDatas =
            [
                new()
                {
                    m_name = "#01#",
                    m_operators = [0, 1, 2, 3],
                    m_usedBuffers = [Access(0, 7, 6), Access(1, 15, 6, true)],
                    m_usedTransformSets = [TrackSet(nBones, allReadBones, writtenBones)],
                    m_usedSimCloths = [0],
                    m_dependencyGraph = graph
                },
                new()
                {
                    m_name = "#00#",
                    m_dependencyGraph = new()
                }
            ]
        };

        return (data, colObjects);
    }

    public static void BuildAll(hkaSkeleton skel, List<Matrix4x4> world, string specPath, string dest)
    {
        var opts = new JsonSerializerOptions { PropertyNameCaseInsensitive = true };
        var spec = JsonSerializer.Deserialize<ClothSpec>(File.ReadAllText(specPath), opts)
            ?? throw new InvalidDataException("Invalid cloth spec");
        var io = new HavokBinarySerializer();
        Directory.CreateDirectory(dest);

        foreach (var part in spec.Parts)
        {
            var container = new hclClothContainer();
            var seenCollidables = new HashSet<hclCollidable>();
            int totalP = 0, totalFixed = 0, totalT = 0, totalOut = 0, totalCol = 0;
            foreach (var cdSpec in part.ClothDatas)
            {
                var (cd, cols) = BuildClothData(cdSpec, skel, world);
                container.m_clothDatas.Add(cd);
                foreach (var c in cols)
                    if (seenCollidables.Add(c))
                        container.m_collidables.Add(c);
                totalP += cdSpec.Positions.Length;
                totalFixed += cdSpec.FixedParticles.Length;
                totalT += cdSpec.Triangles.Length;
                totalOut += cdSpec.BoneOutputs.Length;
                totalCol += cdSpec.Colliders.Length;
            }

            var root = new hkRootLevelContainer
            {
                m_namedVariants =
                [
                    new()
                    {
                        m_name = "Animation Container",
                        m_className = nameof(hkaAnimationContainer),
                        m_variant = new hkaAnimationContainer { m_skeletons = [skel] }
                    },
                    new()
                    {
                        m_name = "Cloth Container",
                        m_className = nameof(hclClothContainer),
                        m_variant = container
                    }
                ]
            };

            using var ms = new MemoryStream();
            io.Write(root, ms);
            var bytes = ms.ToArray();

            // Roundtrip verification (including rt == rt2 determinism check).
            var rtObjs = io.ReadAllObjects(new MemoryStream(bytes)).ToList();
            var rtRoot = rtObjs.OfType<hkRootLevelContainer>().Single();
            var rtSkel = rtObjs.OfType<hkaSkeleton>().Single();
            var rtContainer = rtObjs.OfType<hclClothContainer>().Single();
            Require(rtSkel.m_bones.Select(b => b.m_name).SequenceEqual(skel.m_bones.Select(b => b.m_name))
                && rtSkel.m_parentIndices.SequenceEqual(skel.m_parentIndices), "Skeleton mismatch after roundtrip");
            Require(rtContainer.m_clothDatas.Count == part.ClothDatas.Length, "ClothData count mismatch");

            // Check no t=4/t=5 buffers, exact transform set sizes, exact bone output matrices & collidable offsets.
            double maxBoneErr = 0.0, maxColErr = 0.0;
            var drivenSet = new HashSet<int>();
            foreach (var cd in rtContainer.m_clothDatas)
            {
                Require(cd.m_transformSetDefinitions.Single().m_numTransforms == world.Count, "TransformSet mismatch");
                Require(!cd.m_bufferDefinitions.Any(b => b.m_type is 4 or 5), "Unexpected display buffer in pure bone-driven cloth");
                var sc = cd.m_simClothDatas.Single();
                var pose = sc.m_simClothPoses.Single().m_positions;
                Require(sc.m_collidablePinchingDatas.Count == sc.m_perInstanceCollidables.Count
                    && sc.m_collidableTransformMap.m_transformIndices.Count == sc.m_perInstanceCollidables.Count
                    && sc.m_collidableTransformMap.m_offsets.Count == sc.m_perInstanceCollidables.Count
                    && sc.m_staticCollisionMasks.Count == sc.m_particleDatas.Count
                    && sc.m_perParticlePinchDetectionEnabledFlags.Count == sc.m_particleDatas.Count
                    && sc.m_triangleFlips.Count == (sc.m_triangleIndices.Count / 3 + 7) / 8,
                    $"Parallel array count mismatch in {cd.m_name}");
                for (int ci = 0; ci < sc.m_perInstanceCollidables.Count; ci++)
                {
                    int bi = (int)sc.m_collidableTransformMap.m_transformIndices[ci];
                    var prod = world[bi] * sc.m_collidableTransformMap.m_offsets[ci];
                    double err = (prod.Translation - Vector3.Zero).Length();
                    if (err > maxColErr) maxColErr = err;
                }
                var smbd = cd.m_operators.OfType<hclSimpleMeshBoneDeformOperator>().Single();
                for (int pi = 0; pi < smbd.m_triangleBonePairs.Count; pi++)
                {
                    var pair = smbd.m_triangleBonePairs[pi];
                    int bi = pair.m_boneOffset / 64;
                    int ti = pair.m_triangleOffset / 6;
                    drivenSet.Add(bi);
                    var a = pose[sc.m_triangleIndices[ti * 3]];
                    var b = pose[sc.m_triangleIndices[ti * 3 + 1]];
                    var c = pose[sc.m_triangleIndices[ti * 3 + 2]];
                    var tf = TriangleFrame(new(a.X, a.Y, a.Z), new(b.X, b.Y, b.Z), new(c.X, c.Y, c.Z));
                    var rec = smbd.m_localBoneTransforms[pi] * tf;
                    double err = (rec.Translation - world[bi].Translation).Length();
                    if (err > maxBoneErr) maxBoneErr = err;
                }
            }
            Require(maxColErr < 1e-4 && maxBoneErr < 1e-3,
                $"Post-roundtrip error too high in {part.Part}: col={maxColErr:E2} bone={maxBoneErr:E2}");

            using var ms2 = new MemoryStream();
            io.Write(rtRoot, ms2);
            var bytes2 = ms2.ToArray();
            Require(bytes.AsSpan().SequenceEqual(bytes2), $"Roundtrip non-deterministic for {part.Part}");

            var outPath = Path.Combine(dest, $"{part.Part}_c.hkx");
            File.WriteAllBytes(outPath, bytes);
            Console.WriteLine(
                $"{outPath} cd={part.ClothDatas.Length} p={totalP}(fix={totalFixed}) tri={totalT} " +
                $"out={totalOut}(uniq={drivenSet.Count}) col={totalCol} " +
                $"colErr={maxColErr:E2} boneErr={maxBoneErr:E2} {bytes.Length:n0} bytes");
        }
    }
}
