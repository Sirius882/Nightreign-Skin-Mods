using System.Numerics;
using System.Text;
using System.Text.Json;
using SoulsFormats;
using static System.Console;

record Section(string Part,string Atlas,int Material,int Vertices,int Faces);
partial class Program
{
    static readonly string[] Parts = {"am","bd","hd","lg"};
    static void Check(bool ok,string problem) {
        if (!ok) throw new InvalidDataException(problem);
    }
    static BinderFile FileOf(BND4 b, int id) => b.Files.Single(x=>x.ID==id);
    const string BaseFile = "bd_m_7229.partsbnd.dcx";
    const string FillMaterial = "Lily_Fill_Glow.matxml";
    const string HairMaterial = "Lily_Hair_Glow.matxml";
    const string LegacyFillMaterial = "C[c4911]_FaceBody_Fever.matxml";
    const string LegacyHairMaterial = "C[c4670]_Horn_em.matxml";
    static readonly string[] FillSlots = {
        "C_AMSN__Glow_snp_Texture2D_2_AlbedoMap_0",
        "C_AMSN__Glow_snp_Texture2D_0_MetallicMap_0",
        "C_AMSN__Glow_snp_Texture2D_7_NormalMap_4",
        "C_AMSN__Glow_snp_Texture2D_1_EmissiveMap"
    };
    static void CheckCustomMaterial(string path, float expectedStrength, float[] expectedColor, float[] expectedHalo) {
        string stem = Stem(path);
        Check(stem.Length is >= 6 and <= 96, "Material name must be 6-96 chars: " + stem);
        var info = new FileInfo(path);
        Check(info.Exists && info.Length <= 1024 * 1024, "Missing or oversized matbin: " + path);
        var mat = MATBIN.Read(path);
        object Parameter(string key) => mat.Params.Single(x => x.Name == key).Value;
        Check(Path.GetFileName(mat.ShaderPath) == "C[AMSN]_Glow.spx"
            && mat.SourcePath.Equals(stem + ".matxml", StringComparison.OrdinalIgnoreCase)
            && mat.Samplers.Select(s => s.Type).SequenceEqual(FillSlots)
            && Parameter("GXFT_Emissive") is true && Parameter("g_BlendMode") is 0
            && Parameter("g_GX_bDisableShadowCasting") is false
            && Parameter("g_DiffuseMapColor") is float[] d && d.SequenceEqual(new[] { 1f, 1f, 1f })
            && Parameter("C_AMSN__Glow_snp_0_float_0") is 0f
            && Parameter("C_AMSN__Glow_snp_0_float_1") is float f1 && Math.Abs(f1 - expectedStrength) < 1e-6f
            && Parameter("g_GlowScale") is float[] g && g.Length == 4 && g.Zip(expectedHalo).All(p => Math.Abs(p.First - p.Second) < 1e-6f)
            && Parameter("C_AMSN__Glow_snp_0_color_0") is float[] c && c.All(v => v == 1f)
            && Parameter("C_AMSN__Glow_snp_0_color_1") is float[] e && e.Length == 5 && e.Zip(expectedColor).All(p => Math.Abs(p.First - p.Second) < 1e-6f),
            "Unexpected custom Lily material: " + path);
    }
    static void CheckCustomMaterials(string materialDir) {
        CheckCustomMaterial(Path.Combine(materialDir, Stem(FillMaterial) + ".matbin"), 0.8f,
            new[] { 1f, 1f, 1f, 1f, 1f }, new[] { 1f, 1f, 1f, 0.05f });
        CheckCustomMaterial(Path.Combine(materialDir, Stem(HairMaterial) + ".matbin"), 0.10f,
            new[] { 1f, 1f, 1f, 1f, 1f }, new[] { 1f, 1f, 1f, 0.6f });
    }
    static void RestyleMaterials(string source, string materialDir, string maps, string dest) {
        Check(!Path.GetFullPath(source).Equals(Path.GetFullPath(dest), StringComparison.OrdinalIgnoreCase),
            "Use a separate staging directory");
        CheckCustomMaterials(materialDir);
        Directory.CreateDirectory(dest);
        var hairKeys = new HashSet<string>(StringComparer.Ordinal) { "Lily_Bangs_E", "Lily_Hair_E", "Lily_Braid_E" };
        foreach (string part in Parts) {
            string fileName = $"{part}_m_5050.partsbnd.dcx";
            string srcPath = Path.Combine(source, fileName);
            string dstPath = Path.Combine(dest, fileName);
            var origBnd = BND4.Read(srcPath);
            var bnd = BND4.Read(srcPath);
            var flver = FLVER2.Read(FileOf(bnd, 200).Bytes);
            int changedMtd = 0;
            foreach (var mat in flver.Materials) {
                if (mat.Name == "Lily_Star") {
                    Check(mat.MTD.Equals("C[AMSN].matxml", StringComparison.OrdinalIgnoreCase), "Unexpected Lily_Star material");
                    continue;
                }
                bool isHair = mat.Name is "Lily_Bangs" or "Lily_Hair" or "Lily_Braid";
                string expectedOld = isHair ? LegacyHairMaterial : LegacyFillMaterial;
                string expectedNew = isHair ? HairMaterial : FillMaterial;
                Check(mat.MTD.Equals(expectedOld, StringComparison.OrdinalIgnoreCase)
                    || mat.MTD.Equals(expectedNew, StringComparison.OrdinalIgnoreCase),
                    $"Unexpected MTD on {mat.Name}: {mat.MTD}");
                mat.MTD = expectedNew;
                changedMtd++;
            }
            var tpf = TPF.Read(FileOf(bnd, 100).Bytes);
            int replacedTex = 0;
            if (part == "bd") {
                foreach (var key in hairKeys) {
                    var tex = tpf.Textures.Single(t => t.Name == key);
                    var dds = File.ReadAllBytes(Path.Combine(maps, key + ".dds"));
                    Check(dds.Length == tex.Bytes.Length && dds.AsSpan(0, 148).SequenceEqual(tex.Bytes.AsSpan(0, 148)),
                        "Hair E DDS format or mip count changed: " + key);
                    tex.Bytes = dds;
                    replacedTex++;
                }
                FileOf(bnd, 100).Bytes = tpf.Write();
            }
            FileOf(bnd, 200).Bytes = flver.Write();
            bnd.Write(dstPath);
            ValidateWrittenPart(dstPath, bnd, flver);
            var actualBnd = BND4.Read(dstPath);
            Check(actualBnd.Files.Select(f => f.ID).SequenceEqual(origBnd.Files.Select(f => f.ID)), "Archive IDs changed");
            foreach (var file in origBnd.Files.Where(f => f.ID != 100 && f.ID != 200))
                Check(FileOf(actualBnd, file.ID).Bytes.Span.SequenceEqual(file.Bytes.Span),
                    $"Non-material entry changed in {fileName} [{file.ID}]");
            if (part != "bd")
                Check(FileOf(actualBnd, 100).Bytes.Span.SequenceEqual(FileOf(origBnd, 100).Bytes.Span),
                    $"TPF changed unexpectedly in {fileName}");
            else {
                var oldTpf = TPF.Read(FileOf(origBnd, 100).Bytes);
                var newTpf = TPF.Read(FileOf(actualBnd, 100).Bytes);
                Check(oldTpf.Textures.Count == newTpf.Textures.Count, "Texture count changed");
                foreach (var ot in oldTpf.Textures) {
                    var nt = newTpf.Textures.Single(t => t.Name == ot.Name);
                    Check(ot.Format == nt.Format && ot.Mipmaps == nt.Mipmaps, "Texture header changed: " + ot.Name);
                    if (!hairKeys.Contains(ot.Name))
                        Check(ot.Bytes.AsSpan().SequenceEqual(nt.Bytes), "Unrelated texture changed: " + ot.Name);
                }
            }
            WriteLine($"Restyled {fileName}: {changedMtd} materials, {replacedTex} textures replaced.");
        }
    }
    static readonly string[] Names = ("Master RootPos Pelvis RootRotY RootRotXZ Spine Spine1 Spine2 Neck Head L_Thigh R_Thigh L_Clavicle L_UpperArm L_Forearm L_Hand R_Clavicle R_UpperArm R_Forearm R_Hand L_Calf L_Foot L_Toe0 L_Finger0 L_Finger01 L_Finger02 L_Finger1 L_Finger11 L_Finger2 L_Finger21 L_Finger3 L_Finger31 L_Finger4 L_Finger41 L_Finger12 L_Finger22 L_Finger32 L_Finger42 R_Calf R_Foot R_Toe0 R_Finger0 R_Finger01 R_Finger02 R_Finger1 R_Finger11 R_Finger2 R_Finger21 R_Finger3 R_Finger31 R_Finger4 R_Finger41 R_Finger12 R_Finger22 R_Finger32 R_Finger42").Split(' ');
    static readonly int[] Parents = {-1,0,1,1,3,4,5,6,7,8,2,2,7,12,13,14,7,16,17,18,10,20,21,15,23,24,15,26,15,28,15,30,15,32,27,29,31,33,11,38,39,19,41,42,19,44,19,46,19,48,19,50,45,47,49,51};
    static int[] Mapping(FLVER2 f) {
        var result=Names.Select(name=>f.Nodes.FindIndex(n=>n.Name==name)).ToArray();
        Check(result.All(i=>i is >=0 and <256) && result.Distinct().Count()==56,"Missing standard humanoid bones");
        return result;
    }
    static string Stem(string path) => Path.GetFileNameWithoutExtension(path);
    static Matrix4x4 World(FLVER2 model,int index) {
        var result=Matrix4x4.Identity;
        for (int j=index;j>=0;j=model.Nodes[j].ParentIndex) result*=model.Nodes[j].ComputeLocalTransform();
        return result;
    }
    static void Rig(string dir, string dest) {
        Directory.CreateDirectory(dest);
        var b=BND4.Read(Path.Combine(dir,BaseFile));
        var f=FLVER2.Read(FileOf(b,200).Bytes);
        var nodes=Mapping(f).Select((index,i)=>{
            var p=World(f,index).Translation;
            return new { Name=Names[i],ParentIndex=Parents[i],index,p=new[]{p.X,p.Y,p.Z} };
        });
        File.WriteAllText(Path.Combine(dest,"base.json"),JsonSerializer.Serialize(nodes));
    }
    static FLVER2.Mesh ReadSection(string src,Section s,FLVER2.Mesh template,int index) {
        using var reader=new BinaryReader(File.OpenRead(Path.Combine(src,s.Atlas+".mesh")));
        int nv=reader.ReadInt32(), nf=reader.ReadInt32();
        Check(nv==s.Vertices && nv<65535 && nf==s.Faces,"Invalid mesh counts");
        var mesh=new FLVER2.Mesh {
            UseBoneWeights=true, MaterialIndex=index, NodeIndex=template.NodeIndex,
            VertexBuffers=template.VertexBuffers.Select(b=>new FLVER2.VertexBuffer(b.LayoutIndex)).ToList()
        };
        var lo=new Vector3(float.PositiveInfinity);
        var hi=new Vector3(float.NegativeInfinity);
        Vector3 Read3()=>new(reader.ReadSingle(),reader.ReadSingle(),reader.ReadSingle());
        for(int i=0;i<nv;i++){
            var v=new FLVER.Vertex(2,1,1) { Position=Read3(),Normal=Read3(),NormalW=0 };
            var uv=new Vector3(reader.ReadSingle(),reader.ReadSingle(),0);
            v.UVs.Add(uv); v.UVs.Add(uv);
            v.Tangents.Add(new Vector4(Read3(),reader.ReadSingle()));
            v.Colors.Add(new FLVER.VertexColor(1f,1f,1f,1f));
            mesh.Vertices.Add(v);
            lo=Vector3.Min(lo,v.Position); hi=Vector3.Max(hi,v.Position);
        }
        mesh.BoundingBox=new FLVER2.Mesh.BoundingBoxes { Min=lo,Max=hi,Unk=template.BoundingBox?.Unk??Vector3.Zero };
        foreach(var v in mesh.Vertices) for(int j=0;j<4;j++) v.BoneIndices[j]=reader.ReadByte();
        foreach(var v in mesh.Vertices) for(int j=0;j<4;j++) v.BoneWeights[j]=reader.ReadByte()/255f;
        var faces=Enumerable.Range(0,nf*3).Select(i=>reader.ReadInt32()).ToList();
        Check(reader.BaseStream.Position==reader.BaseStream.Length,"Mesh has trailing data");
        foreach(var fs in template.FaceSets)
            mesh.FaceSets.Add(new FLVER2.FaceSet(fs.Flags,false,s.Atlas.StartsWith("Ink"),fs.Unk06,faces));
        return mesh;
    }

    static void FitBounds(FLVER2 f) {
        var lo=new Vector3(float.PositiveInfinity);
        var hi=new Vector3(float.NegativeInfinity);
        var inv=f.Nodes.Select((node,i)=>{
            Check(Matrix4x4.Invert(World(f,i),out Matrix4x4 r),"Singular bone");
            return r;
        }).ToArray();
        foreach(var mesh in f.Meshes) {
            foreach(var v in mesh.Vertices) {
                lo=Vector3.Min(lo,v.Position); hi=Vector3.Max(hi,v.Position);
                for(int j=0;j<4;j++) {
                    if(v.BoneWeights[j]==0) continue;
                    int bone=v.BoneIndices[j];
                    var p=Vector3.Transform(v.Position,inv[bone]);
                    var node=f.Nodes[bone];
                    node.BoundingBoxMin=Vector3.Min(node.BoundingBoxMin,p);
                    node.BoundingBoxMax=Vector3.Max(node.BoundingBoxMax,p);
                }
            }
        }
        f.Header.BoundingBoxMin=lo-new Vector3(.04f);
        f.Header.BoundingBoxMax=hi+new Vector3(.04f);
        f.Nodes[f.Meshes[0].NodeIndex].BoundingBoxMin=f.Header.BoundingBoxMin;
        f.Nodes[f.Meshes[0].NodeIndex].BoundingBoxMax=f.Header.BoundingBoxMax;
    }

    static void Pack(string reference,string src,string maps,string output,bool animated=false,string model="5050",string materialDir=null) {
        Check(model.Length==4 && model.All(char.IsAsciiDigit),"Expected a four-digit parts ID");
        Directory.CreateDirectory(output);
        var sections=JsonSerializer.Deserialize<List<Section>>(File.ReadAllText(Path.Combine(src,"mesh.json")));
        var rig=animated ? DynamicRig.Read(src) : null;
        if (animated) CheckCustomMaterials(materialDir ?? Path.Combine(output,"..","material"));
        foreach(string part in Parts){
            var bnd=BND4.Read(Path.Combine(reference,BaseFile));
            // Never bring another outfit's Havok or cloth mappings into Lily.
            bnd.Files.RemoveAll(b=>b.ID!=100 && b.ID!=200);
            var f=FLVER2.Read(FileOf(bnd,200).Bytes);
            var remap=animated ? null : Mapping(f);
            var m=f.Materials[0];
            var meshTemplate=f.Meshes[0];
            Check(f.Header.Version==0x20021 && m.MTD.Equals("C[AMSN].matxml",StringComparison.OrdinalIgnoreCase)
                && meshTemplate.BoneIndices.Count==0 && meshTemplate.UseBoneWeights,"Unexpected base FLVER");
            f.Dummies.Clear();
            foreach(var n in f.Nodes) n.Flags &= ~FLVER.Node.NodeFlags.DummyOwner;
            if (animated) meshTemplate.NodeIndex=rig.Rebuild(f,part);
            f.Meshes.Clear();
            f.Materials.Clear();
            var tpf=TPF.Read(FileOf(bnd,100).Bytes);
            tpf.Textures.Clear();
            var textures=new SortedDictionary<string,TPF.Texture>();
            foreach(var s in sections.Where(x=>x.Part==part)){
                Check(s.Material==f.Materials.Count,"Material order mismatch");
                string prefix=$"Lily_{s.Atlas}";
                bool fill=animated && s.Atlas!="Star";
                var material=new FLVER2.Material {
                    Name=prefix, MTD=fill?(s.Atlas is "Bangs" or "Hair" or "Braid"?HairMaterial:FillMaterial):m.MTD,GXIndex=m.GXIndex,Index=f.Materials.Count
                };
                var slots=fill ? FillSlots.Select(key=>new FLVER2.Texture {ParamName=key}) : m.Textures;
                foreach(var tex in slots) {
                    string name=tex.ParamName switch {
                        _ when tex.ParamName.Contains("MetallicMap") =>s.Atlas=="Gold"?"Lily_Gold_M":"Lily_Metal",
                        _ when tex.ParamName.Contains("NormalMap") =>prefix+"_N",
                        _ when tex.ParamName.Contains("AlbedoMap") =>prefix+"_D",
                        _ when tex.ParamName.Contains("EmissiveMap") =>prefix+"_E",
                        _=>throw new InvalidDataException(tex.ParamName)
                    };
                    if(!textures.ContainsKey(name)){
                        var bytes=File.ReadAllBytes(Path.Combine(maps,name+".dds"));
                        int fmt=BitConverter.ToInt32(bytes,128);
                        Check(fmt==(name.EndsWith("_D") || name.EndsWith("_E") ? 99 : 98),"Incorrect BC7 color space: "+name);
                        textures[name]=new TPF.Texture(name,(byte)(fmt==99?112:102),0,bytes,TPF.TPFPlatform.PC);
                    }
                    material.Textures.Add(new FLVER2.Texture(tex.ParamName, name+".tif",tex.TilingScale,tex.TilingTypeU,tex.TilingTypeV,tex.Unk14,tex.Unk18,tex.Unk1C));
                }
                f.Materials.Add(material);
                var mesh=ReadSection(src,s,meshTemplate,material.Index);
                if (!animated) {
                    foreach(var v in mesh.Vertices)
                        for(int j=0;j<4;j++) v.BoneIndices[j]=v.BoneWeights[j]>0?remap[v.BoneIndices[j]]:0;
                } else {
                    CheckWeights(mesh,f.Nodes.Count,meshTemplate.NodeIndex);
                }
                f.Meshes.Add(mesh);
            }
            Check(f.Meshes.Count>0,$"No meshes for {part}");
            FitBounds(f);
            tpf.Textures.AddRange(textures.Values);
            FileOf(bnd,100).Bytes=tpf.Write();
            FileOf(bnd,200).Bytes=f.Write();
            string basename=$"{part}_m_{model}".ToUpperInvariant();
            foreach(var bf in bnd.Files) bf.Name=$@"N:\Lily\{basename}\{basename}{Path.GetExtension(bf.Name)}";
            if (animated) AddAnimations(bnd,src,part,basename,f.Meshes.Count);
            var path=Path.Combine(output,basename.ToLowerInvariant()+".partsbnd.dcx");
            bnd.Write(path);
            if (animated) ValidateWrittenPart(path,bnd,f);
            WriteLine($"Packed {part} {new FileInfo(path).Length:n0} bytes, {f.Meshes.Count} meshes, {textures.Count} textures.");
        }
    }

    static void Verify(string path,string dest,string model,bool animated=false,string fillMtd=null,string hairMtd=null) {
        Directory.CreateDirectory(dest);
        string activeFill=fillMtd ?? FillMaterial;
        string activeHair=hairMtd ?? HairMaterial;
        var files=Directory.GetFiles(path,"*.partsbnd.dcx",SearchOption.AllDirectories);
        var shared=animated ? new SharedRig() : null;
        foreach(var part in Parts) {
            var p=files.Single(x=>Path.GetFileName(x).Equals($"{part}_m_{model}.partsbnd.dcx",StringComparison.OrdinalIgnoreCase));
            var b=BND4.Read(p);
            var name=Path.GetFileName(p).Split('.')[0];
            if (!animated) Check(b.Files.Count==2,"Unexpected file in part");
            var hashes=b.Files.ToDictionary(x=>x.ID,x=>Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(x.Bytes.Span)));
            File.WriteAllText(Path.Combine(dest,name+".hashes.json"),JsonSerializer.Serialize(hashes));
            var f=FLVER2.Read(FileOf(b,200).Bytes);
            var t=TPF.Read(FileOf(b,100).Bytes);
            if (animated) shared.VerifyPart(b,f,part,name,dest);
            var remap=animated ? Enumerable.Range(0,Math.Min(256,f.Nodes.Count)).ToArray() : Mapping(f);
            Check(f.Meshes.Count>0 && f.Skeletons.BaseSkeleton.Count>=56,"No rig");
            foreach(var bf in b.Files) {
                var expected=bf.ID is 700 or 900 ? name+"_c" : name;
                Check(Stem(bf.Name).Equals(expected,StringComparison.OrdinalIgnoreCase),bf.Name);
            }
            using var bw=new BinaryWriter(File.Create(Path.Combine(dest,name+".decoded")));
            bw.Write(f.Meshes.Count);
            var total=0;
            foreach(var mesh in f.Meshes){
                var m=f.Materials[mesh.MaterialIndex];
                Check(mesh.FaceSets.All(s=>s.CullBackfaces==m.Name.StartsWith("Lily_Ink")), "Unexpected culling: "+m.Name);
                bool fill=animated && (m.MTD.Equals(activeFill,StringComparison.OrdinalIgnoreCase) || m.MTD.Equals(activeHair,StringComparison.OrdinalIgnoreCase));
                if (fill) {
                    Check(m.Name!="Lily_Star" && m.Textures.Select(t=>t.ParamName).SequenceEqual(FillSlots)
                        && m.Textures.Select(t=>Stem(t.Path)).SequenceEqual(new[]{
                            m.Name+"_D",m.Name=="Lily_Gold"?"Lily_Gold_M":"Lily_Metal",m.Name+"_N",m.Name+"_E"}),
                        "Wrong Lily glow samplers: "+m.Name);
                } else Check(m.MTD.Equals("C[AMSN].matxml",StringComparison.OrdinalIgnoreCase) && m.Textures.Count==3,"Missing shader");
                if(animated) Check(mesh.VertexBuffers.Count==6 && mesh.VertexBuffers.SelectMany(v=>f.BufferLayouts[v.LayoutIndex])
                    .Select(x=>x.Semantic.ToString()).SequenceEqual(new[]{"Position","Normal","Tangent","BoneIndices","BoneWeights","UV"}),
                    "Lily skin or expression layout changed");
                foreach(var tex in m.Textures){
                    var map=t.Textures.Single(x=>x.Name==Stem(tex.Path));
                    Check(map.Mipmaps>0 && map.Bytes.Length>148 && map.Bytes.AsSpan(0,4).SequenceEqual("DDS "u8),tex.Path);
                    bool srgb=tex.ParamName.Contains("AlbedoMap") || tex.ParamName.Contains("EmissiveMap");
                    Check(map.Format==(srgb?112:102) && BitConverter.ToInt32(map.Bytes,128)==(srgb?99:98),"Wrong texture format: "+map.Name);
                    if(animated || srgb) File.WriteAllBytes(Path.Combine(dest,map.Name+".dds"),map.Bytes);
                    if(tex.ParamName.Contains("AlbedoMap")){
                        bw.Write(map.Name);
                    }
                }
                var idx=mesh.FaceSets.Single(s=>s.Flags==FLVER2.FaceSet.FSFlags.None).Indices;
                Check(idx.Count%3==0 && mesh.FaceSets.Count==6 && mesh.FaceSets.All(s=>s.Indices.SequenceEqual(idx)) && idx.Min()>=0 && idx.Max()<mesh.Vertices.Count,"Broken face set");
                total+=idx.Count/3;
                bw.Write(mesh.Vertices.Count); bw.Write(idx.Count/3);
                foreach(var v in mesh.Vertices) {
                    float sum=0;
                    for(int j=0;j<4;j++){
                        Check(v.BoneWeights[j]==0 || remap.Contains(v.BoneIndices[j]),"Invalid bone");
                        sum+=v.BoneWeights[j];
                    }
                    Check(Math.Abs(sum-1)<.0001 && v.Normal.Length() is >.97f and <1.03f && v.UVs.Count==2 && v.Tangents.Count==1,"Invalid vertex");
                    bw.Write(v.Position.X); bw.Write(v.Position.Y); bw.Write(v.Position.Z);
                    bw.Write(v.Normal.X); bw.Write(v.Normal.Y); bw.Write(v.Normal.Z);
                    bw.Write(v.UVs[0].X); bw.Write(v.UVs[0].Y);
                    for(int j=0;j<4;j++)bw.Write((byte)(animated?v.BoneIndices[j]:(v.BoneWeights[j]>0?Array.IndexOf(remap,v.BoneIndices[j]):0)));
                    for(int j=0;j<4;j++)bw.Write((byte)Math.Round(v.BoneWeights[j]*255));
                }
                foreach(int i in idx)bw.Write(i);
            }
            if(animated) File.WriteAllText(Path.Combine(dest,name+".materials.json"),
                JsonSerializer.Serialize(f.Materials.Select(m=>new {m.Name,m.MTD, maps=m.Textures.ToDictionary(a=>a.ParamName,a=>Stem(a.Path))})));
            WriteLine($"{name} {b.Compression} {f.Meshes.Count} meshes, {total:n0} triangles, {t.Textures.Count} DDS, {(animated?f.Nodes.Count:remap.Length)} mapped nodes.");
        }
    }
    static int Main(string[] args) {
        try { Run(args); return 0; }
        catch(Exception error) { Error.WriteLine(error); return 1; }
    }
    static void Run(string[] args) {
        Encoding.RegisterProvider(CodePagesEncodingProvider.Instance);
        switch (args[0]){


            case "veil-maps":VeilMaps(args[1],args[2],args[3]);break;
            case "restyle-materials":RestyleMaterials(args[1],args[2],args[3],args[4]);break;
            case "slots":Slots(args[1],args[2],args[3]);break;
            case "rig":Rig(args[1],args[2]);break;
            case "pack":Pack(args[1],args[2],args[3],args[4]);break;
            case "verify":Verify(args[1],args[2],args.Length>3?args[3]:"5050");break;
            case "dynamic":Pack(args[1],args[2],args[3],args[4],true,args.Length>5?args[5]:"5050",args.Length>6?args[6]:null);break;
            case "verify-dynamic":Verify(args[1],args[2],args.Length>3?args[3]:"5050",true,args.Length>4?args[4]:null,args.Length>5?args[5]:null);break;
            case "custom-pack":CustomPack(args[1],args[2],args[3],args[4],args[5],args[6]);break;
            case "custom-verify":CustomVerify(args[1],args[2],args[3],args.Length>4?args[4]:null,args.Length>5?args[5]:null);break;
            case "custom-remap":CustomRemap(args[1],args[2],args[3],args[4],args[5]);break;
            default:throw new ArgumentException("Use rig, pack, verify, dynamic, verify-dynamic, custom-pack or custom-verify");
        }
    }
}



