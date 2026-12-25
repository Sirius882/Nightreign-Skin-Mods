using SoulsFormats;

partial class Program
{
    // Work on the local 5050 export only. The launcher owns installed parts.
    static void VeilMaps(string source, string maps, string dest)
    {
        const string name = "am_m_5050.partsbnd.dcx";
        string src = Path.Combine(source, name);
        string dst = Path.Combine(dest, name);
        Check(!Path.GetFullPath(src).Equals(Path.GetFullPath(dst),StringComparison.OrdinalIgnoreCase),
              "Use a separate staging directory");
        var bnd = BND4.Read(src);
        Check(bnd.Files.Select(s=>s.ID).SequenceEqual(new[]{100,200,400}),"Expected Lily arms archive");
        var blob = FileOf(bnd,100);
        var tpf = TPF.Read(blob.Bytes);
        var flver = FLVER2.Read(FileOf(bnd,200).Bytes);
        Check(flver.Materials.Count(m=>m.Name=="Lily_Veil" && m.MTD==FillMaterial)==1,"No Lily veil");
        foreach (var suffix in new[]{"D","N","E"}) {
            var key = "Lily_Veil_" + suffix;
            var tex = tpf.Textures.Single(t=>t.Name==key);
            var dds = File.ReadAllBytes(Path.Combine(maps,key+".dds"));
            Check(dds.Length==tex.Bytes.Length && dds.AsSpan(0,148).SequenceEqual(tex.Bytes.AsSpan(0,148)),
                  "Veil DDS format or mip count changed: "+key);
            tex.Bytes = dds;
        }
        blob.Bytes = tpf.Write();
        Directory.CreateDirectory(dest);
        bnd.Write(dst);
        ValidateWrittenPart(dst,bnd,flver);
        var actual = TPF.Read(FileOf(BND4.Read(dst),100).Bytes);
        Check(tpf.Textures.Count==actual.Textures.Count,"Changed texture count");
        foreach(var tex in tpf.Textures) {
            var check=actual.Textures.Single(t=>t.Name==tex.Name);
            Check(tex.Bytes.AsSpan().SequenceEqual(check.Bytes) && tex.Format==check.Format &&
                  tex.Mipmaps==check.Mipmaps,"DDS differs: "+tex.Name);
        }
    }
}
