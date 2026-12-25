using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using System.Xml;
using LSLib.LS;
using LSLib.LS.Enums;
using LSLib.VirtualTextures;

namespace Bg3Extractor;

class Program
{
    static readonly string Bg3Data = @"F:\Baldurs Gate 3\Data";

    // Priority order: earlier overridden by later
    static readonly string[] MetadataPaks = {
        "Shared.pak",
        "Gustav.pak",
        "GustavX.pak",
        "Patch8_HotFix1.pak",
        "Patch8_HotFix2.pak",
        "Patch8_HotFix3.pak",
    };

    static readonly string[] AssetPaks = {
        "Shared.pak",
        "Models.pak",
        "Materials.pak",
        "Assets.pak",
        "Textures.pak",
        "Textures_1.pak",
        "Textures_2.pak",
        "Textures_3.pak",
        "Gustav.pak",
        "Gustav_Textures.pak",
        "GustavX.pak",
        "Patch8_HotFix1.pak",
        "Patch8_HotFix2.pak",
        "Patch8_HotFix3.pak",
    };

    static int Main(string[] args)
    {
        if (args.Length == 0)
        {
            Console.WriteLine("Commands: find-astarion <outFile> | resolve <outFile> <uuid...> | extract-files <outRoot> <path...> | extract-vtex <outDir> <hash...> | dump-node <pak> <internalPath> <outFile> [filter] | scan-text <pattern> <outFile> | vt-map <outFile>");
            return 1;
        }
        try
        {
            switch (args[0])
            {
                case "find-astarion": FindAstarion(args[1]); break;
                case "resolve": ResolveUuids(args[1], args.Skip(2).ToHashSet(StringComparer.OrdinalIgnoreCase)); break;
                case "extract-files": ExtractFiles(args[1], args.Skip(2).ToArray()); break;
                case "extract-vtex": ExtractVTex(args[1], args.Skip(2).ToArray()); break;
                case "dump-node": DumpNode(args[1], args[2], args[3], args.Length > 4 ? args[4] : null); break;
                case "scan-text": ScanText(args[1], args[2]); break;
                case "vt-map": VtMap(args[1]); break;
                case "search-packages": SearchPackages(args.Skip(1).ToArray()); break;
                case "find-resources": FindResourcesByName(args[1], args.Skip(2).ToArray()); break;
                default:
                    Console.WriteLine("Unknown command: " + args[0]);
                    return 1;
            }
            return 0;
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine(ex.ToString());
            return 2;
        }
    }

    static string GetPakPath(string pakName) => Path.Combine(Bg3Data, pakName);

    static Resource LoadResFromPackagedFile(PackagedFileInfo pf)
    {
        var ext = Path.GetExtension(pf.Name).ToLowerInvariant();
        ResourceFormat fmt = ext switch
        {
            ".lsf" => ResourceFormat.LSF,
            ".lsx" => ResourceFormat.LSX,
            ".lsj" => ResourceFormat.LSJ,
            ".lsb" => ResourceFormat.LSB,
            _ => throw new NotSupportedException(pf.Name)
        };
        var lp = ResourceLoadParameters.FromGameVersion(Game.BaldursGate3);
        using var stream = pf.CreateContentReader();
        return ResourceUtils.LoadResource(stream, fmt, lp);
    }

    static void WriteNode(StringBuilder sb, Node node, int indent)
    {
        var pad = new string(' ', indent * 2);
        sb.AppendLine($"{pad}<node id=\"{node.Name}\">");
        foreach (var kv in node.Attributes.OrderBy(k => k.Key))
        {
            sb.AppendLine($"{pad}  {kv.Key} [{kv.Value.Type}] = {kv.Value.AsString(new NodeSerializationSettings())}");
        }
        foreach (var ck in node.Children.OrderBy(k => k.Key))
        {
            foreach (var ch in ck.Value)
                WriteNode(sb, ch, indent + 1);
        }
        sb.AppendLine($"{pad}</node>");
    }

    static bool NodeMatchesAny(Node node, Func<string, bool> pred, bool deep = false)
    {
        foreach (var kv in node.Attributes)
        {
            var s = kv.Value.Value?.ToString();
            if (s != null && pred(s)) return true;
        }
        if (deep)
        {
            foreach (var ck in node.Children)
                foreach (var ch in ck.Value)
                    if (NodeMatchesAny(ch, pred, true)) return true;
        }
        return false;
    }

    static void FindAstarion(string outFile)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(outFile)!);
        var sb = new StringBuilder();
        var reader = new PackageReader();

        foreach (var pakName in MetadataPaks)
        {
            var p = GetPakPath(pakName);
            if (!File.Exists(p)) continue;
            var pkg = reader.Read(p);
            Console.WriteLine($"Scanning {pakName} ({pkg.Files.Count} files)...");

            foreach (var pf in pkg.Files)
            {
                var n = pf.Name;
                bool isOrigins = n.EndsWith("/Origins/Origins.lsx", StringComparison.OrdinalIgnoreCase);
                bool isCharVis = n.Contains("[PAK]_CharacterVisuals/_merged.lsf", StringComparison.OrdinalIgnoreCase);
                bool isRootTpl = n.EndsWith("/RootTemplates/_merged.lsf", StringComparison.OrdinalIgnoreCase);
                bool isEquip = n.EndsWith("/Stats/Generated/Equipment.txt", StringComparison.OrdinalIgnoreCase);
                bool isArmor = n.EndsWith("/Stats/Generated/Data/Armor.txt", StringComparison.OrdinalIgnoreCase);
                bool isWeapon = n.EndsWith("/Stats/Generated/Data/Weapon.txt", StringComparison.OrdinalIgnoreCase);
                bool isOriginChar = n.EndsWith("/Stats/Generated/Data/Character.txt", StringComparison.OrdinalIgnoreCase);
                bool isCharPreset = n.Contains("CharacterCreationAppearanceVisuals.lsx", StringComparison.OrdinalIgnoreCase);
                bool isAstarionStats = n.Contains("CharacterCreation/Origin", StringComparison.OrdinalIgnoreCase);

                if (isEquip || isArmor || isWeapon || isOriginChar)
                {
                    using var sr = new StreamReader(pf.CreateContentReader(), Encoding.UTF8);
                    var text = sr.ReadToEnd();
                    var blocks = text.Split(new[] { "\r\n\r\n", "\n\n" }, StringSplitOptions.RemoveEmptyEntries);
                    var hits = blocks.Where(b => b.Contains("Astarion", StringComparison.OrdinalIgnoreCase)).ToList();
                    if (hits.Count > 0)
                    {
                        sb.AppendLine($"=== [{pakName}] {n} ({hits.Count} blocks) ===");
                        foreach (var b in hits) sb.AppendLine(b.Trim() + "\n");
                    }
                }
                else if (isOrigins || isCharVis || isRootTpl || isCharPreset || isAstarionStats)
                {
                    var res = LoadResFromPackagedFile(pf);
                    var hits = new List<(string region, Node node)>();
                    foreach (var reg in res.Regions)
                    {
                        foreach (var ck in reg.Value.Children)
                        {
                            foreach (var ch in ck.Value)
                            {
                                bool match = NodeMatchesAny(ch, s => s.Contains("Astarion", StringComparison.OrdinalIgnoreCase), deep: isOrigins);
                                if (match)
                                {
                                    // For RootTemplates, skip pure scenery/FX/cinematic clutter if huge
                                    if (isRootTpl)
                                    {
                                        var type = ch.Attributes.TryGetValue("Type", out var ta) ? ta.Value?.ToString() : "";
                                        var name = ch.Attributes.TryGetValue("Name", out var na) ? na.Value?.ToString() : "";
                                        if (name != null && (name.Contains("CINE_", StringComparison.OrdinalIgnoreCase) || name.Contains("SCN_", StringComparison.OrdinalIgnoreCase)))
                                            continue;
                                    }
                                    hits.Add((reg.Key, ch));
                                }
                            }
                        }
                    }
                    if (hits.Count > 0)
                    {
                        sb.AppendLine($"=== [{pakName}] {n} ({hits.Count} nodes) ===");
                        foreach (var (reg, node) in hits)
                        {
                            sb.AppendLine($"-- Region: {reg}");
                            WriteNode(sb, node, 0);
                        }
                    }
                }
            }
        }
        File.WriteAllText(outFile, sb.ToString(), Encoding.UTF8);
        Console.WriteLine($"Wrote {outFile} ({sb.Length} chars)");
    }

    static bool IsBankFile(string n)
    {
        return n.EndsWith("/_merged.lsf", StringComparison.OrdinalIgnoreCase)
            && !n.Contains("/Levels/", StringComparison.OrdinalIgnoreCase)
            && !n.Contains("/Dialogs", StringComparison.OrdinalIgnoreCase)
            && !n.Contains("/Timeline", StringComparison.OrdinalIgnoreCase);
    }

    static void ResolveUuids(string outFile, HashSet<string> targets)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(outFile)!);
        var sb = new StringBuilder();
        var reader = new PackageReader();
        var found = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

        foreach (var pakName in MetadataPaks)
        {
            var p = GetPakPath(pakName);
            if (!File.Exists(p)) continue;
            var pkg = reader.Read(p);
            Console.WriteLine($"Scanning {pakName} for {targets.Count} UUIDs...");
            foreach (var pf in pkg.Files)
            {
                var n = pf.Name;
                bool check = IsBankFile(n)
                    || n.Contains("CharacterCreation", StringComparison.OrdinalIgnoreCase) && (n.EndsWith(".lsx") || n.EndsWith(".lsf"))
                    || n.Contains("Merged", StringComparison.OrdinalIgnoreCase) && n.EndsWith(".lsf")
                    || n.Contains("Origins.lsx", StringComparison.OrdinalIgnoreCase)
                    || n.Contains("[PAK]_", StringComparison.OrdinalIgnoreCase) && n.EndsWith(".lsf");
                if (!check) continue;
                if (n.Contains("/_Anims/", StringComparison.OrdinalIgnoreCase)) continue;
                if (n.Contains("Sound", StringComparison.OrdinalIgnoreCase)) continue;
                if (n.Contains("VFX", StringComparison.OrdinalIgnoreCase)) continue;
                if (n.Contains("Lighting", StringComparison.OrdinalIgnoreCase)) continue;
                if (n.Contains("Portrait", StringComparison.OrdinalIgnoreCase)) continue;

                Resource res;
                try { res = LoadResFromPackagedFile(pf); }
                catch { continue; }

                foreach (var reg in res.Regions)
                {
                    if (reg.Key is "AnimationBank" or "AnimationSetBank" or "AnimationBlueprintBank" or "VoiceBarkBank" or "SoundBank")
                        continue;
                    foreach (var ck in reg.Value.Children)
                    {
                        foreach (var ch in ck.Value)
                        {
                            string id = null;
                            if (ch.Attributes.TryGetValue("ID", out var a1)) id = a1.Value?.ToString();
                            else if (ch.Attributes.TryGetValue("MapKey", out var a2)) id = a2.Value?.ToString();
                            else if (ch.Attributes.TryGetValue("UUID", out var a3)) id = a3.Value?.ToString();

                            if (id != null && targets.Contains(id))
                            {
                                found.Add(id);
                                sb.AppendLine($"=== [{pakName}] {n} :: {reg.Key} :: ID={id} ===");
                                WriteNode(sb, ch, 0);
                            }
                        }
                    }
                }
            }
        }
        var missing = targets.Where(t => !found.Contains(t)).ToList();
        sb.AppendLine($"=== SUMMARY: Found {found.Count}/{targets.Count} ===");
        if (missing.Count > 0)
            sb.AppendLine("MISSING: " + string.Join(", ", missing));
        File.WriteAllText(outFile, sb.ToString(), Encoding.UTF8);
        Console.WriteLine($"Found {found.Count}/{targets.Count}. Missing: {missing.Count}. Wrote {outFile}");
    }

    static void FindResourcesByName(string outFile, string[] terms)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(outFile)!);
        var sb = new StringBuilder();
        var reader = new PackageReader();
        foreach (var pakName in MetadataPaks)
        {
            var p = GetPakPath(pakName);
            if (!File.Exists(p)) continue;
            var pkg = reader.Read(p);
            Console.WriteLine($"Scanning {pakName} for names: {string.Join(", ", terms)}...");
            foreach (var pf in pkg.Files)
            {
                var n = pf.Name;
                if (!IsBankFile(n)) continue;
                if (n.Contains("/_Anims/", StringComparison.OrdinalIgnoreCase)) continue;
                if (n.Contains("Sound", StringComparison.OrdinalIgnoreCase)) continue;
                if (n.Contains("VFX", StringComparison.OrdinalIgnoreCase)) continue;
                Resource res;
                try { res = LoadResFromPackagedFile(pf); } catch { continue; }
                foreach (var reg in res.Regions)
                {
                    if (reg.Key is "AnimationBank" or "AnimationSetBank" or "AnimationBlueprintBank") continue;
                    foreach (var ck in reg.Value.Children)
                    {
                        foreach (var ch in ck.Value)
                        {
                            var rname = ch.Attributes.TryGetValue("Name", out var na) ? na.Value?.ToString() ?? "" : "";
                            var sfile = ch.Attributes.TryGetValue("SourceFile", out var sa) ? sa.Value?.ToString() ?? "" : "";
                            var gtex = ch.Attributes.TryGetValue("GTexFileName", out var ga) ? ga.Value?.ToString() ?? "" : "";
                            if (terms.Any(t => rname.Contains(t, StringComparison.OrdinalIgnoreCase) || sfile.Contains(t, StringComparison.OrdinalIgnoreCase) || gtex.Contains(t, StringComparison.OrdinalIgnoreCase)))
                            {
                                sb.AppendLine($"=== [{pakName}] {n} :: {reg.Key} ===");
                                WriteNode(sb, ch, 0);
                            }
                        }
                    }
                }
            }
        }
        File.WriteAllText(outFile, sb.ToString(), Encoding.UTF8);
        Console.WriteLine($"Wrote {outFile} ({sb.Length} chars)");
    }

    static void ExtractFiles(string outRoot, string[] paths)
    {
        Directory.CreateDirectory(outRoot);
        var reader = new PackageReader();
        var index = new Dictionary<string, (string pak, PackagedFileInfo pf)>(StringComparer.OrdinalIgnoreCase);

        // Allow passing @fileList.txt
        var targetPaths = new List<string>();
        foreach (var arg in paths)
        {
            if (arg.StartsWith("@"))
                targetPaths.AddRange(File.ReadAllLines(arg.Substring(1)).Select(l => l.Trim()).Where(l => l.Length > 0 && !l.StartsWith("#")));
            else
                targetPaths.Add(arg);
        }
        var targetSet = targetPaths.Select(p => p.Replace('\\', '/')).ToHashSet(StringComparer.OrdinalIgnoreCase);

        foreach (var pakName in AssetPaks)
        {
            var p = GetPakPath(pakName);
            if (!File.Exists(p)) continue;
            Package pkg;
            try { pkg = reader.Read(p); }
            catch (LSLib.LS.NotAPackageException) { continue; }
            foreach (var pf in pkg.Files)
            {
                var norm = pf.Name.Replace('\\', '/');
                if (targetSet.Contains(norm))
                    index[norm] = (pakName, pf);
            }
        }

        int ok = 0;
        foreach (var tp in targetSet)
        {
            if (!index.TryGetValue(tp, out var hit))
            {
                Console.WriteLine($"MISSING: {tp}");
                continue;
            }
            var dst = Path.Combine(outRoot, tp.Replace('/', Path.DirectorySeparatorChar));
            Directory.CreateDirectory(Path.GetDirectoryName(dst)!);
            using var src = hit.pf.CreateContentReader();
            using var fs = File.Create(dst);
            src.CopyTo(fs);
            Console.WriteLine($"OK [{hit.pak}]: {tp} ({new FileInfo(dst).Length} B)");
            ok++;
        }
        Console.WriteLine($"Extracted {ok}/{targetSet.Count} files.");
    }

    static void SearchPackages(string[] terms)
    {
        var reader = new PackageReader();
        foreach (var pakName in AssetPaks)
        {
            var p = GetPakPath(pakName);
            if (!File.Exists(p)) continue;
            Package pkg;
            try { pkg = reader.Read(p); }
            catch (LSLib.LS.NotAPackageException) { continue; }
            foreach (var pf in pkg.Files)
            {
                if (terms.All(t => pf.Name.Contains(t, StringComparison.OrdinalIgnoreCase)))
                    Console.WriteLine($"[{pakName}] {pf.Name} ({pf.Size()} B)");
            }
        }
    }

    static void DumpNode(string pakName, string internalPath, string outFile, string filter)
    {
        var reader = new PackageReader();
        var pkg = reader.Read(GetPakPath(pakName));
        var pf = pkg.Files.FirstOrDefault(f => f.Name.Replace('\\', '/').Equals(internalPath.Replace('\\', '/'), StringComparison.OrdinalIgnoreCase));
        if (pf == null) throw new FileNotFoundException($"{pakName} :: {internalPath}");
        var res = LoadResFromPackagedFile(pf);
        var sb = new StringBuilder();
        foreach (var reg in res.Regions)
        {
            sb.AppendLine($"=== REGION {reg.Key} ===");
            foreach (var ck in reg.Value.Children)
                foreach (var ch in ck.Value)
                {
                    if (filter == null || NodeMatchesAny(ch, s => s.Contains(filter, StringComparison.OrdinalIgnoreCase), true))
                        WriteNode(sb, ch, 0);
                }
        }
        Directory.CreateDirectory(Path.GetDirectoryName(outFile)!);
        File.WriteAllText(outFile, sb.ToString(), Encoding.UTF8);
        Console.WriteLine($"Wrote {outFile}");
    }

    static void ScanText(string pattern, string outFile)
    {
        var sb = new StringBuilder();
        var reader = new PackageReader();
        foreach (var pakName in MetadataPaks)
        {
            var p = GetPakPath(pakName);
            if (!File.Exists(p)) continue;
            Package pkg;
            try { pkg = reader.Read(p); }
            catch (LSLib.LS.NotAPackageException) { continue; }
            foreach (var pf in pkg.Files)
            {
                if (!pf.Name.EndsWith(".txt", StringComparison.OrdinalIgnoreCase)) continue;
                if (!pf.Name.Contains("Stats/Generated", StringComparison.OrdinalIgnoreCase)) continue;
                using var sr = new StreamReader(pf.CreateContentReader(), Encoding.UTF8);
                var text = sr.ReadToEnd();
                if (!text.Contains(pattern, StringComparison.OrdinalIgnoreCase)) continue;
                var blocks = text.Split(new[] { "\r\n\r\n", "\n\n" }, StringSplitOptions.RemoveEmptyEntries);
                var hits = blocks.Where(b => b.Contains(pattern, StringComparison.OrdinalIgnoreCase)).ToList();
                sb.AppendLine($"=== [{pakName}] {pf.Name} ({hits.Count}) ===");
                foreach (var b in hits) sb.AppendLine(b.Trim() + "\n");
            }
        }
        Directory.CreateDirectory(Path.GetDirectoryName(outFile)!);
        File.WriteAllText(outFile, sb.ToString(), Encoding.UTF8);
        Console.WriteLine($"Wrote {outFile} ({sb.Length} chars)");
    }

    static void VtMap(string outFile)
    {
        var sb = new StringBuilder();
        var reader = new PackageReader();
        foreach (var f in Directory.GetFiles(Bg3Data, "VirtualTextures*.pak").OrderBy(x => x))
        {
            Package pkg;
            try { pkg = reader.Read(f); }
            catch (LSLib.LS.NotAPackageException) { continue; }
            sb.AppendLine($"=== {Path.GetFileName(f)} ({pkg.Files.Count} files) ===");
            foreach (var pf in pkg.Files.OrderBy(x => x.Name))
                sb.AppendLine($"  {pf.Name} ({pf.Size()} B)");
        }
        Directory.CreateDirectory(Path.GetDirectoryName(outFile)!);
        File.WriteAllText(outFile, sb.ToString(), Encoding.UTF8);
        Console.WriteLine($"Wrote {outFile}");
    }

    static void ExtractVTex(string outDir, string[] hashes)
    {
        Directory.CreateDirectory(outDir);
        var reader = new PackageReader();

        // Build index of all .gts and .gtp across VirtualTextures*.pak
        var vtFiles = new Dictionary<string, (string pakPath, PackagedFileInfo pf)>(StringComparer.OrdinalIgnoreCase);
        var vtPackages = new List<Package>();
        foreach (var f in Directory.GetFiles(Bg3Data, "VirtualTextures*.pak").OrderBy(x => x))
        {
            Package pkg;
            try { pkg = reader.Read(f); }
            catch (LSLib.LS.NotAPackageException) { continue; }
            vtPackages.Add(pkg);
            foreach (var pf in pkg.Files)
            {
                vtFiles[Path.GetFileName(pf.Name)] = (f, pf);
            }
        }

        // Group requested hashes by first hex digit (bucket)
        var byBucket = hashes
            .Select(h => h.Trim())
            .Where(h => h.Length > 0)
            .Distinct(StringComparer.OrdinalIgnoreCase)
            .GroupBy(h => char.ToLowerInvariant(h[0]));

        var scratchDir = @"E:\NRskin\temp\bg3_vt_cache";
        Directory.CreateDirectory(scratchDir);

        try
        {
            foreach (var grp in byBucket)
            {
                string gtsName = $"Albedo_Normal_Physical_{grp.Key}.gts";
                if (!vtFiles.TryGetValue(gtsName, out var gtsEntry))
                {
                    Console.WriteLine($"MISSING GTS: {gtsName}");
                    continue;
                }
                string gtsPath = Path.Combine(scratchDir, gtsName);
                Console.WriteLine($"Loading {gtsName} from {Path.GetFileName(gtsEntry.pakPath)}...");
                using (var src = gtsEntry.pf.CreateContentReader())
                using (var fs = File.Create(gtsPath))
                    src.CopyTo(fs);

                var vts = new VirtualTileSet(gtsPath, scratchDir);
                var allMeta = vts.FourCCMetadata.ExtractTextureMetadata();
                Console.WriteLine($"  {gtsName}: {allMeta.Count} textures, {vts.PageFileInfos.Count} page files, {vts.TileSetLayers.Length} layers, {vts.TileSetLevels.Length} levels");
                Console.WriteLine($"  Header TileW={vts.Header.TileWidth} TileH={vts.Header.TileHeight} Border={vts.Header.TileBorder} RawTileW={vts.Header.TileWidth - 2 * vts.Header.TileBorder}");
                int rawTileW = vts.Header.TileWidth - 2 * vts.Header.TileBorder;
                int rawTileH = vts.Header.TileHeight - 2 * vts.Header.TileBorder;
                for (int li = 0; li < vts.TileSetLevels.Length; li++)
                    Console.WriteLine($"  Level {li}: {vts.TileSetLevels[li].Width}x{vts.TileSetLevels[li].Height} tiles");

                var neededPageFiles = new HashSet<int>();
                var matched = new List<(string hash, FourCCTextureMeta meta)>();
                foreach (var hash in grp)
                {
                    var meta = allMeta.FirstOrDefault(m => m.Name.Contains(hash, StringComparison.OrdinalIgnoreCase));
                    if (meta == null)
                    {
                        Console.WriteLine($"  MISSING GTex in {gtsName}: {hash}");
                        continue;
                    }
                    matched.Add((hash, meta));
                    int tx0 = meta.X / rawTileW;
                    int ty0 = meta.Y / rawTileH;
                    int tx1 = (meta.X + meta.Width + rawTileW - 1) / rawTileW;
                    int ty1 = (meta.Y + meta.Height + rawTileH - 1) / rawTileH;
                    // Fallback if metadata is already in tile units
                    if (meta.X + meta.Width <= vts.TileSetLevels[0].Width && meta.Y + meta.Height <= vts.TileSetLevels[0].Height && meta.Width < 128 && meta.Height < 128)
                    {
                        tx0 = meta.X; ty0 = meta.Y; tx1 = meta.X + meta.Width; ty1 = meta.Y + meta.Height;
                    }
                    Console.WriteLine($"  MATCH {hash} -> {meta.Name} meta=({meta.X},{meta.Y} {meta.Width}x{meta.Height}) tiles=({tx0}..{tx1},{ty0}..{ty1})");
                    for (int layer = 0; layer < vts.TileSetLayers.Length; layer++)
                    {
                        for (int y = ty0; y < ty1; y++)
                        {
                            for (int x = tx0; x < tx1; x++)
                            {
                                GTSFlatTileInfo tile = default;
                                if (vts.GetTileInfo(0, layer, x, y, ref tile))
                                {
                                    neededPageFiles.Add((int)tile.PageFileIndex);
                                }
                            }
                        }
                    }
                    Console.WriteLine($"  Needed page files so far: {string.Join(", ", neededPageFiles.OrderBy(i => i))}");
                }

                // Extract only needed .gtp page files
                var tempGtps = new List<string>();
                foreach (var pfi in neededPageFiles)
                {
                    var info = vts.PageFileInfos[pfi];
                    var gtpFileName = Path.GetFileName(info.FileName);
                    if (!vtFiles.TryGetValue(gtpFileName, out var gtpEntry))
                    {
                        Console.WriteLine($"  MISSING GTP: {gtpFileName} (referenced as {info.FileName})");
                        continue;
                    }
                    var dst = Path.Combine(scratchDir, info.FileName.Replace('/', Path.DirectorySeparatorChar));
                    Directory.CreateDirectory(Path.GetDirectoryName(dst)!);
                    if (!File.Exists(dst))
                    {
                        Console.WriteLine($"  Extracting page file {gtpFileName} from {Path.GetFileName(gtpEntry.pakPath)} ({gtpEntry.pf.Size()} B)...");
                        using var src = gtpEntry.pf.CreateContentReader();
                        using var fs = File.Create(dst);
                        src.CopyTo(fs);
                        tempGtps.Add(dst);
                    }
                }

                // Extract all 3 layers (BM, NM, PM)
                string[] layerSuffix = { "BM", "NM", "PM" };
                foreach (var (hash, meta) in matched)
                {
                    int tx0 = meta.X / rawTileW;
                    int ty0 = meta.Y / rawTileH;
                    int tx1 = (meta.X + meta.Width + rawTileW - 1) / rawTileW;
                    int ty1 = (meta.Y + meta.Height + rawTileH - 1) / rawTileH;
                    for (int layer = 0; layer < vts.TileSetLayers.Length; layer++)
                    {
                        var suf = layer < layerSuffix.Length ? layerSuffix[layer] : $"L{layer}";
                        BC5Image img = null;
                        try { img = vts.ExtractTexture(0, layer, meta); } catch (Exception ex) { Console.WriteLine($"  ExtractTexture(meta) err: {ex.Message}"); }
                        if (img == null)
                        {
                            // Try tile coordinates (inclusive maxX, maxY or exclusive)
                            img = vts.ExtractTexture(0, layer, tx0, ty0, tx1 - 1, ty1 - 1);
                        }
                        if (img == null)
                        {
                            Console.WriteLine($"  NULL IMG for {meta.Name} layer {layer} ({suf})");
                            continue;
                        }
                        var outPath = Path.Combine(outDir, $"{meta.Name}_{suf}.dds");
                        img.SaveDDS(outPath);
                        Console.WriteLine($"  SAVED {Path.GetFileName(outPath)} ({img.Width}x{img.Height}, {new FileInfo(outPath).Length} B)");
                    }
                }

                vts.ReleasePageFiles();
                vts.Dispose();
                foreach (var t in tempGtps) { try { File.Delete(t); } catch { } }
                try { File.Delete(gtsPath); } catch { }
            }
        }
        finally
        {
            foreach (var p in vtPackages) p.Dispose();
            try { Directory.Delete(scratchDir, true); } catch { }
        }
    }
}
