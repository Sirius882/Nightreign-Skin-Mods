using System.Numerics;
using System.Text.Json;
using SoulsFormats;
using static System.Console;
using Node = SoulsFormats.FLVER.Node;
using Bone = SoulsFormats.FLVER2.SkeletonSet.Bone;

partial class Program
{
    record CustomSpec(
        string Prefix,
        string Carrier,
        string Model,
        string FillMaterial,
        string HairMaterial,
        float FillStrength,
        float[] FillHalo,
        float HairStrength,
        float[] HairHalo,
        string[] HairAtlases,
        string[] UnchangedAtlases,
        string[] MetalAtlases,
        string[] ClothParts,
        string CutoutMaterial = null,
        float CutoutStrength = 0.8f,
        float[] CutoutHalo = null,
        string[] CutoutAtlases = null,
        int[] HairAlphaRef = null,
        int[] CutoutAlphaRef = null,
        string[] PartsList = null
    );

    static CustomSpec LoadSpec(string path) =>
        JsonSerializer.Deserialize<CustomSpec>(File.ReadAllText(path),
            new JsonSerializerOptions { PropertyNameCaseInsensitive = true });

    static void CheckAlphaRef(string path, int[] expectedAlphaRef)
    {
        if (expectedAlphaRef == null) return;
        var mat = MATBIN.Read(path);
        var ar = mat.Params.Single(x => x.Name == "g_AlphaRef").Value as int[];
        Check(ar != null && ar.Length == 2 && ar[0] == expectedAlphaRef[0] && ar[1] == expectedAlphaRef[1],
            $"Unexpected g_AlphaRef on {path}: {(ar == null ? "null" : string.Join(",", ar))}");
    }

    static void CheckCustomSpecMaterials(CustomSpec spec, string materialDir)
    {
        CheckCustomMaterial(Path.Combine(materialDir, Stem(spec.FillMaterial) + ".matbin"),
            spec.FillStrength, new[] { 1f, 1f, 1f, 1f, 1f }, spec.FillHalo);
        string hairPath = Path.Combine(materialDir, Stem(spec.HairMaterial) + ".matbin");
        CheckCustomMaterial(hairPath, spec.HairStrength, new[] { 1f, 1f, 1f, 1f, 1f }, spec.HairHalo);
        CheckAlphaRef(hairPath, spec.HairAlphaRef);
        if (!string.IsNullOrEmpty(spec.CutoutMaterial))
        {
            string cutoutPath = Path.Combine(materialDir, Stem(spec.CutoutMaterial) + ".matbin");
            CheckCustomMaterial(cutoutPath, spec.CutoutStrength, new[] { 1f, 1f, 1f, 1f, 1f },
                spec.CutoutHalo ?? spec.FillHalo);
            CheckAlphaRef(cutoutPath, spec.CutoutAlphaRef);
        }
    }

    static int RebuildCustomRig(DynamicRig rig, FLVER2 f, string part, string carrierName)
    {
        var nodes = new Node[rig.Bones.Length];
        var order = rig.Orders[part].Select((name, i) => (name, i)).ToDictionary(t => t.name, t => (short)t.i);
        var lastChild = new Dictionary<short, short>();
        foreach (Joint bone in rig.Bones)
        {
            short index = order[bone.name];
            short parent = bone.parent < 0 ? (short)-1 : order[rig.Bones[bone.parent].name];
            var node = nodes[index] = new Node
            {
                Name = bone.name, ParentIndex = parent, Translation = XYZ(bone.translation),
                Scale = XYZ(bone.scale), Rotation = EulerXZY(bone.rotation),
                Flags = bone.name == carrierName ? Node.NodeFlags.Mesh | Node.NodeFlags.Bone : Node.NodeFlags.Bone
            };
            if (lastChild.TryGetValue(parent, out var prev))
            {
                nodes[prev].NextSiblingIndex = index;
                node.PreviousSiblingIndex = prev;
            }
            else if (parent >= 0) nodes[parent].FirstChildIndex = index;
            lastChild[parent] = index;
        }
        f.Nodes = nodes.ToList();
        f.Skeletons = new FLVER2.SkeletonSet();
        foreach (var set in new[] { f.Skeletons.BaseSkeleton, f.Skeletons.AllSkeletons })
        {
            for (int i = 0; i < nodes.Length; i++)
            {
                var n = nodes[i];
                set.Add(new Bone(i)
                {
                    ParentIndex = n.ParentIndex, FirstChildIndex = n.FirstChildIndex,
                    NextSiblingIndex = n.NextSiblingIndex, PreviousSiblingIndex = n.PreviousSiblingIndex
                });
            }
        }
        return order[carrierName];
    }

    static void AddCustomAnimations(BND4 bnd, string src, string part, string basename, int meshes, string prefix, bool hasCloth)
    {
        byte[] Hkx(string name)
        {
            var bytes = File.ReadAllBytes(Path.Combine(src, "hkx", name));
            CheckTag(bytes, name);
            return bytes;
        }
        string dir = $@"N:\{prefix}\{basename}";
        const Binder.FileFlags flags = Binder.FileFlags.Flag1;
        var animation = new BND4 { Version = bnd.Version };
        animation.Files.Add(new BinderFile(flags, SkeletonId, $@"{dir}\hkx\skeleton.hkx", Hkx("skeleton.hkx")));
        bnd.Files.Add(new BinderFile(flags, 400, $@"{dir}\{basename}.anibnd", animation.Write()));
        if (hasCloth)
        {
            bnd.Files.Add(new BinderFile(flags, 700, $@"{dir}\{basename}_c.clm2", EmptyClm(meshes)));
            bnd.Files.Add(new BinderFile(flags, 900, $@"{dir}\{basename}_c.hkx", Hkx(part + "_c.hkx")));
        }
    }

    static DynamicRig ReadCustomRig(string src, string carrier)
    {
        var bones = JsonSerializer.Deserialize<Joint[]>(File.ReadAllText(Path.Combine(src, "skeleton.json")));
        var orders = JsonSerializer.Deserialize<Dictionary<string, string[]>>(File.ReadAllText(Path.Combine(src, "orders.json")));
        Check(bones.Length is >= 56 and < short.MaxValue, "Invalid skeleton size");
        for (int i = 0; i < bones.Length; i++)
        {
            var bone = bones[i];
            Check(!string.IsNullOrWhiteSpace(bone.name) && !bone.name.Contains('\0'), "Invalid node name");
            Check(bone.parent >= -1 && bone.parent < i, "Unexpected parent order for " + bone.name);
        }
        var names = bones.Select(x => x.name).ToHashSet();
        Check(names.Count == bones.Length && names.Contains(carrier), "Non-unique names or absent mesh carrier: " + carrier);
        foreach (string part in Parts)
            Check(orders[part].Length == bones.Length && names.SetEquals(orders[part]), "Invalid node order for " + part);
        return new(bones, orders);
    }

    static void CustomPack(string specPath, string reference, string src, string maps, string output, string materialDir)
    {
        var spec = LoadSpec(specPath);
        Check(spec.Model.Length == 4 && spec.Model.All(char.IsAsciiDigit), "Expected a four-digit parts ID");
        Directory.CreateDirectory(output);
        var sections = JsonSerializer.Deserialize<List<Section>>(File.ReadAllText(Path.Combine(src, "mesh.json")));
        var rig = ReadCustomRig(src, spec.Carrier);
        CheckCustomSpecMaterials(spec, materialDir);
        var hairSet = spec.HairAtlases.ToHashSet(StringComparer.Ordinal);
        var cutoutSet = (spec.CutoutAtlases ?? Array.Empty<string>()).ToHashSet(StringComparer.Ordinal);
        var unchangedSet = spec.UnchangedAtlases.ToHashSet(StringComparer.Ordinal);
        var metalSet = spec.MetalAtlases.ToHashSet(StringComparer.Ordinal);
        var clothSet = spec.ClothParts.ToHashSet(StringComparer.Ordinal);
        string p = spec.Prefix + "_";
        string[] activeParts = spec.PartsList ?? Parts;
        foreach (string part in activeParts)
        {
            var bnd = BND4.Read(Path.Combine(reference, BaseFile));
            bnd.Files.RemoveAll(b => b.ID != 100 && b.ID != 200);
            var f = FLVER2.Read(FileOf(bnd, 200).Bytes);
            var m = f.Materials[0];
            var meshTemplate = f.Meshes[0];
            Check(f.Header.Version == 0x20021 && m.MTD.Equals("C[AMSN].matxml", StringComparison.OrdinalIgnoreCase)
                && meshTemplate.BoneIndices.Count == 0 && meshTemplate.UseBoneWeights, "Unexpected base FLVER");
            f.Dummies.Clear();
            foreach (var n in f.Nodes) n.Flags &= ~Node.NodeFlags.DummyOwner;
            meshTemplate.NodeIndex = RebuildCustomRig(rig, f, part, spec.Carrier);
            f.Meshes.Clear();
            f.Materials.Clear();
            var tpf = TPF.Read(FileOf(bnd, 100).Bytes);
            tpf.Textures.Clear();
            var textures = new SortedDictionary<string, TPF.Texture>();
            foreach (var s in sections.Where(x => x.Part == part))
            {
                Check(s.Material == f.Materials.Count, "Material order mismatch");
                string prefix = p + s.Atlas;
                bool fill = !unchangedSet.Contains(s.Atlas);
                string mtd = !fill ? m.MTD
                    : cutoutSet.Contains(s.Atlas) ? spec.CutoutMaterial
                    : hairSet.Contains(s.Atlas) ? spec.HairMaterial
                    : spec.FillMaterial;
                var material = new FLVER2.Material
                {
                    Name = prefix,
                    MTD = mtd,
                    GXIndex = m.GXIndex,
                    Index = f.Materials.Count
                };
                var slots = fill ? FillSlots.Select(key => new FLVER2.Texture { ParamName = key }) : m.Textures;
                foreach (var tex in slots)
                {
                    string name = tex.ParamName switch
                    {
                        _ when tex.ParamName.Contains("MetallicMap") => File.Exists(Path.Combine(maps, prefix + "_M.dds")) ? prefix + "_M" : (metalSet.Contains(s.Atlas) ? p + "Gold_M" : p + "Metal"),
                        _ when tex.ParamName.Contains("NormalMap") => prefix + "_N",
                        _ when tex.ParamName.Contains("AlbedoMap") => prefix + "_D",
                        _ when tex.ParamName.Contains("EmissiveMap") => prefix + "_E",
                        _ => throw new InvalidDataException(tex.ParamName)
                    };
                    if (!textures.ContainsKey(name))
                    {
                        var bytes = File.ReadAllBytes(Path.Combine(maps, name + ".dds"));
                        int fmt = BitConverter.ToInt32(bytes, 128);
                        Check(fmt == (name.EndsWith("_D") || name.EndsWith("_E") ? 99 : 98), "Incorrect BC7 color space: " + name);
                        textures[name] = new TPF.Texture(name, (byte)(fmt == 99 ? 112 : 102), 0, bytes, TPF.TPFPlatform.PC);
                    }
                    material.Textures.Add(new FLVER2.Texture(tex.ParamName, name + ".tif", tex.TilingScale, tex.TilingTypeU, tex.TilingTypeV, tex.Unk14, tex.Unk18, tex.Unk1C));
                }
                f.Materials.Add(material);
                var mesh = ReadSection(src, s, meshTemplate, material.Index);
                CheckWeights(mesh, f.Nodes.Count, meshTemplate.NodeIndex);
                f.Meshes.Add(mesh);
            }
            Check(f.Meshes.Count > 0, $"No meshes for {part}");
            FitBounds(f);
            tpf.Textures.AddRange(textures.Values);
            FileOf(bnd, 100).Bytes = tpf.Write();
            FileOf(bnd, 200).Bytes = f.Write();
            string basename = $"{part}_m_{spec.Model}".ToUpperInvariant();
            foreach (var bf in bnd.Files) bf.Name = $@"N:\{spec.Prefix}\{basename}\{basename}{Path.GetExtension(bf.Name)}";
            AddCustomAnimations(bnd, src, part, basename, f.Meshes.Count, spec.Prefix, clothSet.Contains(part));
            var path = Path.Combine(output, basename.ToLowerInvariant() + ".partsbnd.dcx");
            bnd.Write(path);
            ValidateWrittenPart(path, bnd, f);
            WriteLine($"Packed {part} {new FileInfo(path).Length:n0} bytes, {f.Meshes.Count} meshes, {textures.Count} textures.");
        }
    }

    static void CustomVerify(string specPath, string path, string dest, string modelOverride = null, string mtdMapJson = null)
    {
        var spec = LoadSpec(specPath);
        string model = modelOverride ?? spec.Model;
        Directory.CreateDirectory(dest);
        var mtdRemap = mtdMapJson == null
            ? new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase)
            : JsonSerializer.Deserialize<Dictionary<string, string>>(mtdMapJson)
                .ToDictionary(kv => kv.Key, kv => kv.Value, StringComparer.OrdinalIgnoreCase);
        string activeFill = mtdRemap.GetValueOrDefault(spec.FillMaterial, spec.FillMaterial);
        string activeHair = mtdRemap.GetValueOrDefault(spec.HairMaterial, spec.HairMaterial);
        string activeCutout = string.IsNullOrEmpty(spec.CutoutMaterial)
            ? null
            : mtdRemap.GetValueOrDefault(spec.CutoutMaterial, spec.CutoutMaterial);
        var clothSet = spec.ClothParts.ToHashSet(StringComparer.Ordinal);
        var metalSet = spec.MetalAtlases.ToHashSet(StringComparer.Ordinal);
        var unchangedSet = spec.UnchangedAtlases.ToHashSet(StringComparer.Ordinal);
        string p = spec.Prefix + "_";
        var files = Directory.GetFiles(path, "*.partsbnd.dcx", SearchOption.AllDirectories);
        Dictionary<string, (string, Matrix4x4)> transforms = null;
        byte[] skeleton = null;
        string[] activeParts = spec.PartsList ?? Parts;
        foreach (string part in activeParts)
        {
            var fp = files.Single(x => Path.GetFileName(x).Equals($"{part}_m_{model}.partsbnd.dcx", StringComparison.OrdinalIgnoreCase));
            var b = BND4.Read(fp);
            var name = Path.GetFileName(fp).Split('.')[0];
            var hashes = b.Files.ToDictionary(x => x.ID, x => Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(x.Bytes.Span)));
            File.WriteAllText(Path.Combine(dest, name + ".hashes.json"), JsonSerializer.Serialize(hashes));
            var f = FLVER2.Read(FileOf(b, 200).Bytes);
            var t = TPF.Read(FileOf(b, 100).Bytes);
            bool hasCloth = clothSet.Contains(part);
            int[] ids = hasCloth ? [100, 200, 400, 700, 900] : [100, 200, 400];
            Check(b.Files.Select(file => file.ID).SequenceEqual(ids), "Unexpected entries in " + name);
            var ani = BND4.Read(FileOf(b, 400).Bytes);
            var hkx = FileOf(ani, SkeletonId);
            Check(ani.Files.Count == 1 && Path.GetFileName(hkx.Name) == "skeleton.hkx", "Invalid ANIBND");
            var renamed = hkx.Name.Replace(name, (part + "_m_" + spec.Model).ToUpperInvariant(), StringComparison.OrdinalIgnoreCase);
            string origPath = hkx.Name;
            hkx.Name = renamed;
            var raw = ani.Write();
            hkx.Name = origPath;
            File.WriteAllText(Path.Combine(dest, name + ".anibnd.json"), JsonSerializer.Serialize(new
            {
                path = hkx.Name, normalizedPath = renamed, id = hkx.ID, flags = hkx.Flags, version = ani.Version,
                normalizedHash = Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(raw))
            }));
            CheckTag(hkx.Bytes.Span, hkx.Name);
            skeleton ??= hkx.Bytes.ToArray();
            Check(hkx.Bytes.Span.SequenceEqual(skeleton), "Inconsistent Havok skeletons");
            File.WriteAllBytes(Path.Combine(dest, name + ".skeleton.hkx"), skeleton);
            if (hasCloth)
            {
                Check(FileOf(b, 700).Bytes.Span.SequenceEqual(EmptyClm(f.Meshes.Count)), "Invalid CLM2");
                var cloth = FileOf(b, 900);
                CheckTag(cloth.Bytes.Span, cloth.Name);
                File.WriteAllBytes(Path.Combine(dest, name + "_c.hkx"), cloth.Bytes.ToArray());
            }
            var nodes = f.Nodes;
            var carrier = nodes.FindIndex(n => n.Name == spec.Carrier);
            Check(carrier >= 0 && nodes[carrier].Flags.HasFlag(Node.NodeFlags.Mesh), "Missing mesh carrier");
            foreach (var mesh in f.Meshes) CheckWeights(mesh, nodes.Count, carrier);
            var pose = new Dictionary<string, (string, Matrix4x4)>();
            for (int i = 0; i < nodes.Count; i++)
            {
                var n = nodes[i];
                pose.Add(n.Name, (n.ParentIndex < 0 ? null : nodes[n.ParentIndex].Name, n.ComputeLocalTransform()));
            }
            transforms ??= pose;
            Check(transforms.Count == pose.Count && pose.All(x => transforms.TryGetValue(x.Key, out var tr) && x.Value == tr),
                "Parts do not share one rig");
            File.WriteAllText(Path.Combine(dest, name + ".order.json"), JsonSerializer.Serialize(nodes.Select(n => n.Name).ToArray()));
            using var bw = new BinaryWriter(File.Create(Path.Combine(dest, name + ".decoded")));
            bw.Write(f.Meshes.Count);
            int total = 0;
            foreach (var mesh in f.Meshes)
            {
                var m = f.Materials[mesh.MaterialIndex];
                string atlas = m.Name.StartsWith(p) ? m.Name[p.Length..] : m.Name;
                Check(mesh.FaceSets.All(s => s.CullBackfaces == atlas.StartsWith("Ink")), "Unexpected culling: " + m.Name);
                bool fill = m.MTD.Equals(activeFill, StringComparison.OrdinalIgnoreCase)
                    || m.MTD.Equals(activeHair, StringComparison.OrdinalIgnoreCase)
                    || (activeCutout != null && m.MTD.Equals(activeCutout, StringComparison.OrdinalIgnoreCase));
                if (fill)
                {
                    var expectedMetal = m.Textures.Single(tx => tx.ParamName.Contains("MetallicMap")).Path;
                    string expectedMetalStem = Stem(expectedMetal);
                    Check(expectedMetalStem == m.Name + "_M" || expectedMetalStem == (metalSet.Contains(atlas) ? p + "Gold_M" : p + "Metal"),
                        "Wrong metallic map: " + m.Name + " -> " + expectedMetalStem);
                    Check(!unchangedSet.Contains(atlas) && m.Textures.Select(tx => tx.ParamName).SequenceEqual(FillSlots)
                        && m.Textures.Select(tx => Stem(tx.Path)).SequenceEqual(new[] {
                            m.Name + "_D", expectedMetalStem, m.Name + "_N", m.Name + "_E"
                        }), "Wrong glow samplers: " + m.Name);
                }
                else
                {
                    Check(m.MTD.Equals("C[AMSN].matxml", StringComparison.OrdinalIgnoreCase) && m.Textures.Count == 3, "Missing shader on " + m.Name);
                }
                foreach (var tex in m.Textures)
                {
                    var map = t.Textures.Single(x => x.Name == Stem(tex.Path));
                    Check(map.Mipmaps > 0 && map.Bytes.Length > 148 && map.Bytes.AsSpan(0, 4).SequenceEqual("DDS "u8), tex.Path);
                    bool srgb = tex.ParamName.Contains("AlbedoMap") || tex.ParamName.Contains("EmissiveMap");
                    Check(map.Format == (srgb ? 112 : 102) && BitConverter.ToInt32(map.Bytes, 128) == (srgb ? 99 : 98), "Wrong texture format: " + map.Name);
                    File.WriteAllBytes(Path.Combine(dest, map.Name + ".dds"), map.Bytes);
                    if (tex.ParamName.Contains("AlbedoMap")) bw.Write(map.Name);
                }
                var idx = mesh.FaceSets.Single(s => s.Flags == FLVER2.FaceSet.FSFlags.None).Indices;
                Check(idx.Count % 3 == 0 && mesh.FaceSets.Count == 6 && mesh.FaceSets.All(s => s.Indices.SequenceEqual(idx)) && idx.Min() >= 0 && idx.Max() < mesh.Vertices.Count, "Broken face set");
                total += idx.Count / 3;
                bw.Write(mesh.Vertices.Count); bw.Write(idx.Count / 3);
                foreach (var v in mesh.Vertices)
                {
                    float sum = 0;
                    for (int j = 0; j < 4; j++) { Check(v.BoneWeights[j] == 0 || v.BoneIndices[j] < nodes.Count, "Invalid bone"); sum += v.BoneWeights[j]; }
                    Check(Math.Abs(sum - 1) < .0001 && v.Normal.Length() is > .97f and < 1.03f && v.UVs.Count == 2 && v.Tangents.Count == 1, "Invalid vertex");
                    bw.Write(v.Position.X); bw.Write(v.Position.Y); bw.Write(v.Position.Z);
                    bw.Write(v.Normal.X); bw.Write(v.Normal.Y); bw.Write(v.Normal.Z);
                    bw.Write(v.UVs[0].X); bw.Write(v.UVs[0].Y);
                    for (int j = 0; j < 4; j++) bw.Write((byte)v.BoneIndices[j]);
                    for (int j = 0; j < 4; j++) bw.Write((byte)Math.Round(v.BoneWeights[j] * 255));
                }
                foreach (int i in idx) bw.Write(i);
            }
            File.WriteAllText(Path.Combine(dest, name + ".materials.json"),
                JsonSerializer.Serialize(f.Materials.Select(m => new { m.Name, m.MTD, maps = m.Textures.ToDictionary(a => a.ParamName, a => Stem(a.Path)) })));
            WriteLine($"{name} {b.Compression} {f.Meshes.Count} meshes, {total:n0} triangles, {t.Textures.Count} DDS, {f.Nodes.Count} mapped nodes.");
        }
    }

    static void CustomRemap(string specPath, string sourceDir, string destDir, string newModel, string mtdMapJson)
    {
        var spec = LoadSpec(specPath);
        Check(newModel.Length == 4 && newModel.All(char.IsAsciiDigit), "Expected four-digit target model ID");
        var remap = JsonSerializer.Deserialize<Dictionary<string, string>>(mtdMapJson)
            .ToDictionary(kv => kv.Key, kv => kv.Value, StringComparer.OrdinalIgnoreCase);
        Directory.CreateDirectory(destDir);
        string[] activeParts = spec.PartsList ?? Parts;
        foreach (string part in activeParts)
        {
            string srcFile = Path.Combine(sourceDir, $"{part}_m_{spec.Model}.partsbnd.dcx");
            string dstFile = Path.Combine(destDir, $"{part}_m_{newModel}.partsbnd.dcx");
            var bnd = BND4.Read(srcFile);
            var flver = FLVER2.Read(FileOf(bnd, 200).Bytes);
            int changed = 0;
            foreach (var mat in flver.Materials)
            {
                if (remap.TryGetValue(mat.MTD, out var mapped))
                {
                    mat.MTD = mapped;
                    changed++;
                }
                else
                {
                    mat.MTD = mat.MTD.ToLowerInvariant();
                }
            }
            FileOf(bnd, 200).Bytes = flver.Write();
            string oldStem = $"{part}_m_{spec.Model}".ToUpperInvariant();
            string newStem = $"{part}_m_{newModel}".ToUpperInvariant();
            foreach (var bf in bnd.Files)
            {
                bf.Name = bf.Name.Replace(oldStem, newStem, StringComparison.OrdinalIgnoreCase);
                if (bf.ID == 400)
                {
                    var ani = BND4.Read(bf.Bytes);
                    foreach (var af in ani.Files)
                        af.Name = af.Name.Replace(oldStem, newStem, StringComparison.OrdinalIgnoreCase);
                    bf.Bytes = ani.Write();
                }
            }
            bnd.Write(dstFile);
            ValidateWrittenPart(dstFile, bnd, flver);
            WriteLine($"Remapped {part}_m_{newModel}.partsbnd.dcx ({changed} custom MTDs).");
        }
    }
}
