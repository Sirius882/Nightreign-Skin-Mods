using System.Buffers.Binary;
using System.Numerics;
using System.Text.Json;
using SoulsFormats;
using Node = SoulsFormats.FLVER.Node;
using Bone = SoulsFormats.FLVER2.SkeletonSet.Bone;

partial class Program
{
    const string Carrier = "LilyMeshCarrier";
    const int SkeletonId = 1000000;

    record Joint(string name, int parent, float[] translation, double[] rotation, float[] scale);

    // System.Numerics uses row vectors. SoulsFormats composes Rx * Rz * Ry.
    // Resolve the gimbal case by folding X into Y, then verify the result.
    static Vector3 EulerXZY(double[] q) {
        Check(q.Length==4,"Expected a quaternion in XYZW order");
        double size=Math.Sqrt(q.Sum(t=>t*t));
        Check(double.IsFinite(size) && Math.Abs(size-1)<.005,"Invalid bind quaternion");
        double x=q[0]/size, y=q[1]/size, z=q[2]/size, w=q[3]/size;
        double m11=1-2*(y*y+z*z), m12=2*(x*y+z*w), m13=2*(x*z-y*w);
        double m22=1-2*(x*x+z*z), m31=2*(x*z+y*w), m32=2*(y*z-x*w), m33=1-2*(x*x+y*y);
        double cz=Math.Sqrt(m11*m11+m13*m13);
        float rx=cz<1e-7 ? 0 : (float)Math.Atan2(-m32,m22);
        float ry=(float)(cz<1e-7 ? Math.Atan2(m31,m33) : Math.Atan2(-m13,m11));
        float rz=(float)Math.Atan2(m12,cz);
        var matrix=Matrix4x4.CreateRotationX(rx)*Matrix4x4.CreateRotationZ(rz)*Matrix4x4.CreateRotationY(ry);
        var expected=new Quaternion((float)x,(float)y,(float)z,(float)w);
        Check(Math.Abs(Quaternion.Dot(expected,Quaternion.CreateFromRotationMatrix(matrix)))>.999999f,
              "Quaternion conversion mismatch");
        return new(rx,ry,rz);
    }

    static Vector3 XYZ(float[] xyz) {
        Check(xyz.Length==3 && xyz.All(float.IsFinite),"Invalid transform");
        return new(xyz[0],xyz[1],xyz[2]);
    }

    record DynamicRig(Joint[] Bones, Dictionary<string,string[]> Orders) {
        public static DynamicRig Read(string src) {
            var bones=JsonSerializer.Deserialize<Joint[]>(File.ReadAllText(Path.Combine(src,"skeleton.json")));
            var orders=JsonSerializer.Deserialize<Dictionary<string,string[]>>(File.ReadAllText(Path.Combine(src,"orders.json")));
            Check(bones.Length is >=56 and <short.MaxValue,"Invalid skeleton size");
            for (int i=0;i<bones.Length;i++) {
                var bone=bones[i];
                Check(!string.IsNullOrWhiteSpace(bone.name) && !bone.name.Contains('\0'),"Invalid node name");
                Check(bone.parent>=-1 && bone.parent<i,"Unexpected parent order for "+bone.name);
            }
            var names=bones.Select(x=>x.name).ToHashSet();
            Check(names.Count==bones.Length && names.Contains(Carrier),"Non-unique names or absent mesh carrier");
            foreach(string part in Parts)
                Check(orders[part].Length==bones.Length && names.SetEquals(orders[part]),"Invalid node order for "+part);
            return new(bones,orders);
        }

        public int Rebuild(FLVER2 f,string part) {
            var nodes=new Node[Bones.Length];
            var order=Orders[part].Select((name,i)=>(name,i)).ToDictionary(t=>t.name,t=>(short)t.i);
            var lastChild=new Dictionary<short,short>();
            // Visit in canonical parent-first order; store every link in this
            // part's palette order, including unweighted poses beyond byte 255.
            foreach (Joint bone in Bones) {
                short index=order[bone.name];
                short parent=bone.parent<0 ? (short)-1 : order[Bones[bone.parent].name];
                var node=nodes[index]=new Node {
                    Name=bone.name, ParentIndex=parent, Translation=XYZ(bone.translation),
                    Scale=XYZ(bone.scale), Rotation=EulerXZY(bone.rotation),
                    Flags=bone.name==Carrier ? Node.NodeFlags.Mesh|Node.NodeFlags.Bone : Node.NodeFlags.Bone
                };
                if (lastChild.TryGetValue(parent,out var prev)) {
                    nodes[prev].NextSiblingIndex=index;
                    node.PreviousSiblingIndex=prev;
                } else if (parent>=0) nodes[parent].FirstChildIndex=index;
                lastChild[parent]=index;
            }
            f.Nodes=nodes.ToList();
            f.Skeletons=new FLVER2.SkeletonSet();
            foreach (var set in new[]{f.Skeletons.BaseSkeleton,f.Skeletons.AllSkeletons}) {
                for (int i=0;i<nodes.Length;i++) {
                    var n=nodes[i];
                    set.Add(new Bone(i) {
                        ParentIndex=n.ParentIndex, FirstChildIndex=n.FirstChildIndex,
                        NextSiblingIndex=n.NextSiblingIndex, PreviousSiblingIndex=n.PreviousSiblingIndex
                    });
                }
            }
            return order[Carrier];
        }
    }

    static void CheckWeights(FLVER2.Mesh mesh,int count,int carrier) {
        Check(mesh.NodeIndex==carrier && mesh.BoneIndices.Count==0 && mesh.UseBoneWeights,
              "Expected weighted mesh with direct node indices");
        foreach(var v in mesh.Vertices) {
            for(int j=0;j<4;j++) {
                int i=v.BoneIndices[j];
                Check(i>=0 && i<count && i<256 && (v.BoneWeights[j]==0 || i!=carrier),
                      "Invalid weighted node or weighted mesh carrier");
            }
        }
    }

    static bool WithCloth(string part) => part is "hd" or "bd";
    static byte[] EmptyClm(int meshes) {
        // Empty vertex overrides, one zeroed 16-byte entry per FLVER mesh.
        var buffer=new byte[40+16*meshes];
        "CLM2"u8.CopyTo(buffer);
        BinaryPrimitives.WriteInt32LittleEndian(buffer.AsSpan(8),0x10001);
        BinaryPrimitives.WriteInt32LittleEndian(buffer.AsSpan(20),meshes);
        BinaryPrimitives.WriteInt32LittleEndian(buffer.AsSpan(24),40);
        BinaryPrimitives.WriteInt32LittleEndian(buffer.AsSpan(36),40);
        return buffer;
    }

    static void CheckTag(ReadOnlySpan<byte> bytes,string name) {
        Check(bytes.Length>=32 && bytes.Slice(4,4).SequenceEqual("TAG0"u8)
            && (BinaryPrimitives.ReadUInt32BigEndian(bytes)&0x3FFFFFFF)==bytes.Length,
            "Invalid Havok tagfile "+name);
    }

    static void AddAnimations(BND4 bnd,string src,string part,string basename,int meshes) {
        byte[] Hkx(string name) {
            var bytes=File.ReadAllBytes(Path.Combine(src,"hkx",name));
            CheckTag(bytes,name);
            return bytes;
        }
        string dir=$@"N:\Lily\{basename}";
        const Binder.FileFlags flags=Binder.FileFlags.Flag1;
        var animation=new BND4 { Version=bnd.Version };
        animation.Files.Add(new BinderFile(flags,SkeletonId,$@"{dir}\hkx\skeleton.hkx",Hkx("skeleton.hkx")));
        bnd.Files.Add(new BinderFile(flags,400,$@"{dir}\{basename}.anibnd",animation.Write()));
        if (WithCloth(part) || File.Exists(Path.Combine(src,"hkx",part+"_c.hkx"))) {
            bnd.Files.Add(new BinderFile(flags,700,$@"{dir}\{basename}_c.clm2",EmptyClm(meshes)));
            bnd.Files.Add(new BinderFile(flags,900,$@"{dir}\{basename}_c.hkx",Hkx(part+"_c.hkx")));
        }
    }

    static void ValidateWrittenPart(string path,BND4 expected,FLVER2 source) {
        var actual=BND4.Read(path);
        foreach(var file in expected.Files)
            Check(FileOf(actual,file.ID).Bytes.Span.SequenceEqual(file.Bytes.Span),
                  $"Archive readback mismatch in {path} [{file.ID}]");
        var result=FLVER2.Read(FileOf(actual,200).Bytes);
        Check(source.Nodes.Count==result.Nodes.Count,"Node count changed");
        for(int i=0;i<source.Nodes.Count;i++) {
            var n=source.Nodes[i];
            var m=result.Nodes[i];
            Check(n.Name==m.Name && n.ParentIndex==m.ParentIndex && n.Flags==m.Flags &&
                  n.ComputeLocalTransform()==m.ComputeLocalTransform(),"Node changed after write: "+n.Name);
        }
    }

    class SharedRig {
        Dictionary<string,(string,Matrix4x4)> transforms;
        byte[] skeleton;

        public void VerifyPart(BND4 b,FLVER2 f,string part,string name,string dest) {
            bool hasCloth=WithCloth(part) || b.Files.Any(file=>file.ID is 700 or 900);
            int[] ids=hasCloth?[100,200,400,700,900]:[100,200,400];
            Check(b.Files.Select(file=>file.ID).SequenceEqual(ids),"Unexpected entries in "+name);
            var ani=BND4.Read(FileOf(b,400).Bytes);
            var hkx=FileOf(ani,SkeletonId);
            Check(ani.Files.Count==1 && Path.GetFileName(hkx.Name)=="skeleton.hkx","Invalid ANIBND");
            var renamed = hkx.Name.Replace(name,(part+"_m_5050").ToUpperInvariant(),StringComparison.OrdinalIgnoreCase);
            string originalPath=hkx.Name;
            hkx.Name=renamed;
            var raw=ani.Write();
            hkx.Name=originalPath;
            File.WriteAllText(Path.Combine(dest,name+".anibnd.json"),JsonSerializer.Serialize(new {
                path=hkx.Name, normalizedPath=renamed, id=hkx.ID, flags=hkx.Flags, version=ani.Version,
                normalizedHash=Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(raw))
            }));
            CheckTag(hkx.Bytes.Span,hkx.Name);
            skeleton??=hkx.Bytes.ToArray();
            Check(hkx.Bytes.Span.SequenceEqual(skeleton),"Inconsistent Havok skeletons");
            File.WriteAllBytes(Path.Combine(dest,name+".skeleton.hkx"),skeleton);
            if(hasCloth) {
                Check(FileOf(b,700).Bytes.Span.SequenceEqual(EmptyClm(f.Meshes.Count)),"Invalid CLM2");
                var cloth=FileOf(b,900);
                CheckTag(cloth.Bytes.Span,cloth.Name);
                File.WriteAllBytes(Path.Combine(dest,name+"_c.hkx"),cloth.Bytes.ToArray());
            }
            var nodes=f.Nodes;
            Check(nodes.Count==f.Skeletons.BaseSkeleton.Count && nodes.Count==f.Skeletons.AllSkeletons.Count,
                  "Incomplete FLVER skeleton");
            var carrier=nodes.FindIndex(n=>n.Name==Carrier);
            Check(carrier>=0 && nodes[carrier].Flags.HasFlag(Node.NodeFlags.Mesh),"Missing mesh carrier");
            foreach(var mesh in f.Meshes) CheckWeights(mesh,nodes.Count,carrier);
            var pose=new Dictionary<string,(string,Matrix4x4)>();
            for(int i=0;i<nodes.Count;i++) {
                var n=nodes[i];
                foreach(var set in new[]{f.Skeletons.BaseSkeleton,f.Skeletons.AllSkeletons}) {
                    var bone=set[i];
                    Check(bone.NodeIndex==i && n.ParentIndex==bone.ParentIndex && n.FirstChildIndex==bone.FirstChildIndex
                        && n.NextSiblingIndex==bone.NextSiblingIndex && n.PreviousSiblingIndex==bone.PreviousSiblingIndex,
                        "Skeleton links differ for "+n.Name);
                }
                int depth=0;
                for(int parent=n.ParentIndex;parent!=-1;parent=nodes[parent].ParentIndex)
                    Check(parent>=0 && parent<nodes.Count && ++depth<nodes.Count,"Invalid parent chain");
                if(n.PreviousSiblingIndex>=0)
                    Check(nodes[n.PreviousSiblingIndex].NextSiblingIndex==i && nodes[n.PreviousSiblingIndex].ParentIndex==n.ParentIndex,
                          "Invalid previous sibling");
                else if(n.ParentIndex>=0) Check(nodes[n.ParentIndex].FirstChildIndex==i,"Invalid first child");
                if(n.NextSiblingIndex>=0) Check(nodes[n.NextSiblingIndex].PreviousSiblingIndex==i,"Invalid next sibling");
                pose.Add(n.Name,(n.ParentIndex<0 ? null : nodes[n.ParentIndex].Name,n.ComputeLocalTransform()));
            }
            transforms??=pose;
            Check(transforms.Count==pose.Count && pose.All(x=>transforms.TryGetValue(x.Key,out var t) && x.Value==t),
                  "Parts do not share one rig");
            var order=nodes.Select(n=>n.Name).ToArray();
            File.WriteAllText(Path.Combine(dest,name+".order.json"),JsonSerializer.Serialize(order));
        }
    }
}
