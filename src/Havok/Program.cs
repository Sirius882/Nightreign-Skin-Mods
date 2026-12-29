using System.Numerics;
using System.Text.Json;
using HKLib.hk2018;
using HKLib.Serialization.hk2018.Binary;
using static System.Numerics.Matrix4x4;

record Node(string Name, int Parent, float[] Translation, float[] Rotation, float[] Scale);

class Generator
{
    readonly hkaSkeleton skeleton = new() { m_name = "Master" };
    readonly List<Matrix4x4> world = [];
    readonly HavokBinarySerializer io = new();

    static void Require(bool valid, string message)
    {
        if (!valid) throw new InvalidDataException(message);
    }

    Generator(Node[] nodes)
    {
        Require(nodes.Length is > 1 and <= 32767 && nodes[0].Name == "Master", "Expected Master root");
        for (int i = 0; i < nodes.Length; i++)
        {
            var n = nodes[i];
            Require(i == 0 ? n.Parent == -1 : n.Parent >= 0 && n.Parent < i, $"Invalid parent of {n.Name}");
            Require(!string.IsNullOrWhiteSpace(n.Name), $"Unnamed bone at {i}");
            Require(n.Translation.Length == 3 && n.Scale.Length == 3 && n.Rotation.Length == 4, $"Invalid pose of {n.Name}");
            var t = new Vector3(n.Translation);
            var s = new Vector3(n.Scale);
            var q = new Quaternion(n.Rotation[0], n.Rotation[1], n.Rotation[2], n.Rotation[3]);
            Require(Math.Abs(q.LengthSquared() - 1) < .002f && n.Scale.All(v => v > 0), $"Invalid scale or quaternion of {n.Name}");
            q = Quaternion.Normalize(q);
            skeleton.m_parentIndices.Add((short)n.Parent);
            skeleton.m_bones.Add(new() { m_name = n.Name, m_lockTranslation = i != 0 });
            skeleton.m_referencePose.Add(new() { m_scale = new(s, 0), m_rotation = q, m_translation = new(t, 0) });
            var local = CreateScale(s) * CreateFromQuaternion(q) * CreateTranslation(t);
            world.Add(n.Parent < 0 ? local : local * world[n.Parent]);
        }
    }

    hkRootLevelContainer Root() => new() {
        m_namedVariants = [new() {
            m_name = "Animation Container", m_className = nameof(hkaAnimationContainer),
            m_variant = new hkaAnimationContainer { m_skeletons = [skeleton] }
        }]
    };

    // A rigid triangle in the local XY plane. A separate unweighted leaf
    // receives its transform. No render vertices are controlled by this graph.
    const float Size = .025f;
    static readonly Vector4[] Triangle = [new(0,0,0,1), new(Size,0,0,1), new(0,Size,0,1)];

    static Matrix4x4 LocalFrame()
    {
        var a = new Vector3(Triangle[0].X, Triangle[0].Y, Triangle[0].Z);
        var b = new Vector3(Triangle[1].X, Triangle[1].Y, Triangle[1].Z);
        var c = new Vector3(Triangle[2].X, Triangle[2].Y, Triangle[2].Z);
        var center = (a+b+c)/3;
        var x = a - center;
        var y = b - center;
        var z = Vector3.Cross(x, y);
        Require(Invert(new(x.X,x.Y,x.Z,0, y.X,y.Y,y.Z,0, z.X,z.Y,z.Z,0,
                           center.X,center.Y,center.Z,1), out var inverse), "Invalid triangle frame");
        return inverse;
    }

    hclSimClothData Storage(int index, string name, bool fixedTriangle)
    {
        float mass = fixedTriangle ? 0 : 1;
        var data = new hclSimClothData {
            m_name = name,
            m_doNormals = true, m_totalMass = 3*mass,
            m_triangleIndices = [0,1,2], m_triangleFlips = [0],
            m_staticCollisionMasks = [0,0,0],
            m_perParticlePinchDetectionEnabledFlags = [false,false,false],
            m_collidableTransformMap = new() { m_transformSetIndex = -1 },
            m_transferMotionData = new() { m_maxTranslationBlend = 1, m_maxRotationBlend = 1 },
            m_landscapeCollisionData = new() {
                m_landscapeRadius = .05f, m_stuckParticlesStretchFactorSq = 9, m_collisionTolerance = .2f
            },
            m_simClothPoses = [new() {
                m_name = "DefaultClothPose",
                m_positions = Triangle.Select(t => Vector4.Transform(t, world[index])).ToList()
            }]
        };
        foreach (var _ in Triangle)
            data.m_particleDatas.Add(new() { m_mass = mass, m_invMass = mass, m_friction = .5f });
        if (fixedTriangle)
        {
            data.m_fixedParticles = [0,1,2];
            data.m_simOpIds = [2];
        }
        else
        {
            data.m_simulationInfo.m_gravity = new(0,-9.81f,0,0);
            data.m_simulationInfo.m_globalDampingPerSecond = .001f;
        }
        return data;
    }

    static hclBufferDefinition Buffer(string name, int kind, int subtype = 0)
    {
        bool scratch = kind == 6;
        hclBufferDefinition b = scratch ? new hclScratchBufferDefinition { m_storeNormals = true } : new hclBufferDefinition();
        b.m_name = name;
        b.m_type = kind; b.m_subType = subtype;
        b.m_numVertices = 3; b.m_numTriangles = scratch ? 0u : 1u;
        var layout = b.m_bufferLayout;
        layout.m_numSlots = 2;
        layout.m_triangleFormat = scratch ? hclBufferLayout.TriangleFormat.TF_OTHER : hclBufferLayout.TriangleFormat.TF_THREE_INT16S;
        for (byte i = 0; i < 4; ++i)
        {
            layout.m_elementsLayout[i] = i < 2 ? new() { m_slotId=i, m_vectorSize=16 }
                : new() { m_vectorConversion = (hclRuntimeConversionInfo.VectorConversion)250 };
            layout.m_slots[i] = i < 2 ? new() { m_stride=16, m_flags=hclBufferLayout.SlotFlags.SF_16BYTE_ALIGNED_START } : new();
        }
        return b;
    }

    static hclClothState.BufferAccess Access(uint buffer, byte position, byte normal, bool triangles=false)
    {
        var result = new hclClothState.BufferAccess { m_bufferIndex = buffer, m_shadowBufferIndex = buffer };
        result.m_bufferUsage.m_perComponentFlags[0] = position;
        result.m_bufferUsage.m_perComponentFlags[1] = normal;
        result.m_bufferUsage.m_trianglesRead = triangles;
        return result;
    }

    hclClothState.TransformSetAccess Track(int leaf, byte flags)
    {
        hkBitField Field(bool set)
        {
            var values = new uint[(world.Count + 31)/32];
            if (set) values[leaf/32] = 1u << (leaf % 32);
            return new() { m_storage = new() { m_numBits = world.Count, m_words = [..values] } };
        }
        var access = new hclClothState.TransformSetAccess();
        var usage = access.m_transformSetUsage;
        usage.m_perComponentFlags[0] = flags;
        for (int i = 0; i < 2; i++)
            usage.m_perComponentTransformTrackers.Add(new() {
                m_read = Field(i == 0 && (flags & 1) != 0),
                m_readBeforeWrite = Field(i == 0 && (flags & 8) != 0),
                m_written = Field(i == 0 && (flags & 2) != 0)
            });
        return access;
    }

    hclBoneSpaceSkinPNOperator Skin(int leaf)
    {
        var block = new hclBoneSpaceDeformer.FourBlendEntryBlock();
        var data = new hclBoneSpaceDeformer.LocalBlockPN();
        for (int i = 0; i < 16; i++)
        {
            var normal = data.m_localNormal[i] = new hkPackedVector3();
            normal.m_values[3] = 12288;
            if (i%4 != 0) continue;
            int v = Math.Min(2, i/4);
            block.m_vertexIndices[i/4] = (ushort)v;
            data.m_localPosition[i] = Triangle[v];
            normal.m_values[2] = short.MaxValue;
        }
        return new() {
            m_name = "LilyProxySkin", m_operatorID = 0, m_transformSubset = [(ushort)leaf],
            m_usedBuffers = [Access(0,6,6)], m_usedTransformSets = [Track(leaf,9)],
            m_boneSpaceDeformer = new() {
                m_fourBlendEntries = [block], m_controlBytes = [0], m_endVertexIndex = 2
            },
            m_localPNs = [data]
        };
    }

    static hclStateDependencyGraph Graph() => new() {
        m_multiThreadable = true, m_rootBranchIds = [0],
        m_branches = [
            new() { m_branchId=0, m_stateOperatorIndices=[0], m_childBranches=[1,2] },
            new() { m_branchId=1, m_stateOperatorIndices=[1,2], m_parentBranches=[0], m_childBranches=[3] },
            new() { m_branchId=2, m_stateOperatorIndices=[3], m_parentBranches=[0], m_childBranches=[3] },
            new() { m_branchId=3, m_stateOperatorIndices=[4,5], m_parentBranches=[1,2] }
        ],
        m_children = [[1,3],[2],[4],[4],[5],[]],
        m_parents = [[],[0],[1],[0],[2,3],[4]]
    };

    hclClothData Register(int leaf, string name)
    {
        var data = new hclClothData {
            m_name = name, m_targetPlatform = hclClothData.Platform.HCL_PLATFORM_X64,
            m_transformSetDefinitions = [new() { m_name="Master", m_type=1, m_numTransforms=(uint)world.Count }],
            m_simClothDatas = [Storage(leaf,name+"Fixed",true),Storage(leaf,name+"Result",false)],
            m_bufferDefinitions = [Buffer(name+"Input",6),Buffer(name+"Output",1,1),Buffer(name+"Sim",1)],
            m_clothStateDatas = [
                new() {
                    m_name="#01#", m_operators=[0,1,2,3,4,5],
                    m_usedBuffers=[Access(0,7,7),Access(1,15,6,true),Access(2,15,6)],
                    m_usedTransformSets=[Track(leaf,11)], m_usedSimCloths=[0,1], m_dependencyGraph=Graph()
                },
                new() { m_name="#00#", m_dependencyGraph=new() }
            ],
            m_operators = [
                Skin(leaf),
                new hclMoveParticlesOperator {
                    m_name="LilyPin", m_operatorID=1, m_usedBuffers=[Access(0,1,0),Access(2,6,0)],
                    m_vertexParticlePairs=[new(),new(){m_vertexIndex=1,m_particleIndex=1},new(){m_vertexIndex=2,m_particleIndex=2}]
                },
                new hclSimulateOperator {
                    m_name="LilyRegister", m_operatorID=2, m_usedBuffers=[Access(2,15,6)],
                    m_simulateOpConfigs=[new() { m_name="Fixed", m_constraintExecution=[-1],
                        m_subSteps=1, m_numberOfSolveIterations=1, m_useAllInstanceCollidables=true, m_adaptConstraintStiffness=true }]
                },
                new hclCopyVerticesOperator {
                    m_name="LilyCopy", m_operatorID=3, m_usedBuffers=[Access(0,1,1),Access(1,6,6)],
                    m_inputBufferIdx=0, m_outputBufferIdx=1, m_numberOfVertices=3, m_copyNormals=true
                },
                new hclBlendSomeVerticesOperator {
                    m_name="LilyBlend", m_operatorID=4, m_usedBuffers=[Access(1,15,0),Access(2,1,0)],
                    m_bufferIdx_A=2, m_bufferIdx_B=1, m_bufferIdx_C=1,
                    m_blendVertices=new(){m_vertexIndices=[0,1,2]},
                    m_dynamicBlendData=new(){m_defaultWeight=1,m_transitionPeriod=2,m_mapToSCurve=true}
                },
                new hclSimpleMeshBoneDeformOperator {
                    m_name="LilyOutput", m_operatorID=5, m_usedBuffers=[Access(1,1,0,true)],
                    m_usedTransformSets=[Track(leaf,2)], m_inputBufferIdx=1,
                    m_triangleBonePairs=[new() {m_boneOffset=checked((ushort)(leaf*64))}],
                    m_localBoneTransforms=[LocalFrame()]
                }
            ]
        };
        return data;
    }

    void Write(string dest, string part, string leafName = null)
    {
        var root = Root();
        int leaf = -1;
        if (leafName != null)
        {
            leaf = skeleton.m_bones.FindIndex(n => n.m_name == leafName);
            Require(leaf is > 0 and < 1024 && skeleton.m_bones.Count(n => n.m_name == leafName) == 1
                && !skeleton.m_parentIndices.Contains((short)leaf), $"Need a unique, unweighted leaf bone (index 1..1023): {leafName}");
            var cloth = new hclClothContainer { m_clothDatas = [Register(leaf, "Lily_" + part + "_Registration")] };
            root.m_namedVariants.Add(new() {
                m_name="Cloth Container", m_className=nameof(hclClothContainer), m_variant=cloth
            });
        }
        using var ms = new MemoryStream();
        io.Write(root, ms);
        var bytes = ms.ToArray();
        var objects = io.ReadAllObjects(new MemoryStream(bytes)).ToList();
        var check = objects.OfType<hkaSkeleton>().Single();
        Require(check.m_bones.Select(n=>n.m_name).SequenceEqual(skeleton.m_bones.Select(n=>n.m_name))
            && check.m_parentIndices.SequenceEqual(skeleton.m_parentIndices), "Skeleton changed during encoding");
        Require(check.m_referencePose.Count == world.Count, "Pose count changed");
        for (int i=0; i<world.Count; i++)
        {
            var a = check.m_referencePose[i];
            var b = skeleton.m_referencePose[i];
            Require(a.m_translation==b.m_translation && a.m_scale==b.m_scale && a.m_rotation==b.m_rotation, $"Pose changed at bone {i}");
        }
        if (leaf >= 0)
        {
            var data = objects.OfType<hclClothContainer>().Single().m_clothDatas.Single();
            var output = data.m_operators.OfType<hclSimpleMeshBoneDeformOperator>().Single();
            Require(data.m_transformSetDefinitions.Single().m_numTransforms == world.Count
                && data.m_simClothDatas[0].m_fixedParticles.SequenceEqual(new ushort[] {0,1,2})
                && data.m_bufferDefinitions.Count(b=>b is hclScratchBufferDefinition)==1
                && output.m_triangleBonePairs.Single().m_boneOffset == leaf * 64, "Invalid registration");
        }
        var path = Path.Combine(dest, leaf < 0 ? "skeleton.hkx" : part+"_c.hkx");
        File.WriteAllBytes(path, bytes);
        Console.WriteLine($"{path} {world.Count} bones, {bytes.Length} bytes, leaf {leaf}");
    }

    static void Main(string[] args)
    {
        if (args.Length == 4 && args[2] == "--cloth")
        {
            var nodes = JsonSerializer.Deserialize<Node[]>(File.ReadAllText(args[0]), new JsonSerializerOptions { PropertyNameCaseInsensitive=true });
            var generator = new Generator(nodes);
            Directory.CreateDirectory(args[1]);
            generator.Write(args[1],"skeleton");
            ClothBuilder.BuildAll(generator.skeleton, generator.world, args[3], args[1]);
            return;
        }
        if (args.Length is < 3 or > 4)
            throw new ArgumentException("Havok skeleton.json output_dir (--cloth spec.json | body_leaf [head_leaf])");
        var nodesLegacy = JsonSerializer.Deserialize<Node[]>(File.ReadAllText(args[0]), new JsonSerializerOptions { PropertyNameCaseInsensitive=true });
        var generatorLegacy = new Generator(nodesLegacy);
        Directory.CreateDirectory(args[1]);
        generatorLegacy.Write(args[1],"skeleton");
        generatorLegacy.Write(args[1],"bd",args[2]);
        if (args.Length == 4)
        {
            Require(args[3] != args[2], "Use a separate unweighted leaf for each part");
            generatorLegacy.Write(args[1],"hd",args[3]);
        }
    }
}
