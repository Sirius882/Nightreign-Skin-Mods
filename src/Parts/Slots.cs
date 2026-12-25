using SoulsFormats;
using System.Text.Json;
partial class Program
{
    // Follow all four protector references. A model in the launcher index is
    // not by itself evidence that the game's current regulation uses the same IDs.
    static void Slots(string game, string defs, string dest)
    {
        var b=SFUtil.DecryptNightreignRegulation(game);
        PARAM Table(string key) {
            var p=PARAM.Read(b.Files.Single(x=>Stem(x.Name)==key).Bytes);
            p.ApplyParamdef(PARAMDEF.XmlDeserialize(Path.Combine(defs,key+".xml")));
            return p;
        }
        var armor=Table("EquipParamProtector").Rows.ToDictionary(x=>(long)x.ID,x=>Convert.ToInt32(x["equipModelId"].Value));
        var rows=new Dictionary<long,int[]>();
        foreach (var r in Table("CharaInitParam").Rows.Where(a=>a.ID>=1700000 && a.ID<1800000)) {
            int[] models=new[]{"equip_Helm","equip_Armer","equip_Gaunt","equip_Leg"}
                .Select(k=>armor.GetValueOrDefault(Convert.ToInt64(r[k].Value),-1)).ToArray();
            if(models.Any(m=>m is >=7900 and <=7909 or 7840 or 8400))rows[r.ID]=models;
        }
        File.WriteAllText(dest,JsonSerializer.Serialize(rows));
    }
}
