# 黑夜君临自制皮肤（NRChimi / 基米包）

> **更新说明（修复 [Issue #1](https://github.com/Sirius882/Nightreign-Skin-Mods/issues/1)）**：
> - 旧版 `v1.7z` 仅打包了已重命名材质的 `.partsbnd.dcx`，缺少对应的自定义 `.matbin` 文件导致模型隐身，且物理 JSON / 表情 BIN 写死了作者本机的 `slot 0/1` ID。
> - 新版 **`v2.7z`** 已改为完整的启动器源包（同时包含 `parts/`、`material/*.matbin`、`skin.json`），并附带自动槽位适配脚本 [`tools/install_skin_pose.py`](tools/install_skin_pose.py)（双击 `安装物理和表情.bat` 即可）。

## 使用方法（v2 推荐）

1. **退出游戏**，解压对应的 `v2.7z` 压缩包。
2. 若之前导入过旧版 `v1` 卡片，请先在启动器里删除旧卡片。
3. 在启动器中导入**完整皮肤文件夹**（例如 `莉莉·精调/`、`蜜桃冰/`、`阿斯代伦/`，文件夹内必须同时包含 `parts/`、`material/`、`skin.json`）。
   - 启动器会自动分配空闲槽位、注册自定义 `.matbin`、设置 `glow: true` 并显示 `partInfo` 部位名称。
4. 双击运行 **`安装物理和表情.bat`**（需要 Python 3.11+，无第三方依赖），按提示输入你的基米包 / NRChimi 根目录（或 `Launcher\App\Data` 目录）路径。
   - 也可以在命令行执行：
     ```powershell
     python -B -X utf8 tools/install_skin_pose.py --root "<基米包根目录>"
     ```
   - 加 `--check` 可仅做只读检查，加 `--dry-run` 可预览改动，加 `--no-menu` 可跳过衣柜表情菜单写入。
5. 脚本会自动完成以下操作（写入前自动备份原文件至 `SponsorPose\_nrskin_backup\<时间戳>\`）：
   - 读取 `<DATA>\Skins\_user\user-skins.json` 中各皮肤的实际 `slot` / `model`（兼容 10 槽、30 槽及任意槽位）。
   - 按 `1720000 + 100 * hero + (slot + 1)` 重写 `<Prefix>-<model>.json` 与 `expressions/<tag>-morph.bin`（偏移 `0x90` 处的 10 个小端 `uint32`）。
   - 安全合并 `config.toml` 的 `[[profiles]]`（含精确 `sha256`）与 `expressions/faces.tsv`（UTF-8 无 BOM + CRLF，不改动共用的 `events.tsv`）。
   - 若存在 `WardrobePanel\WardrobePanel\expressions\menu.tsv`，一并登记 15 表情切换菜单。
   - 若检测到旧版 `v1` 缺失材质且 `glow=false`，会打印警告提示重新导入新版完整目录。

## 手动迁移说明（备选）

如果不想运行脚本，手动操作时请注意：
1. 在 `<DATA>\Skins\_user\user-skins.json` 查看实际 `slot` 和 `model`，算出 10 个 `skinIds = [1720000 + 100 * h + (slot + 1) for h in range(10)]`。
2. 复制 `<Prefix>-*.json` 到 `SponsorPose\pose-retarget\`，重命名并修改 `"name"` 和 `"skinIds"`，计算小写 `sha256` 合并进 `config.toml`。
3. 复制 `<tag>-morph.bin` 到 `SponsorPose\pose-retarget\expressions\`，修改偏移 `0x90` 处的 40 字节（10 个小端 `uint32`）。
4. 向 `expressions\faces.tsv` 追加对应标签（`lily` / `peach` / `astarion`）的 27 行映射（UTF-8 无 BOM + CRLF，勿重复，勿动 `events.tsv`）。

## 维护提示

- 启动器或整合包更新后有时会重置 `config.toml` 与 `faces.tsv`，更新后重新运行一次 `安装物理和表情.bat`（或 `install_skin_pose.py`）即可恢复。
- 重新打包 `v2` 发布压缩包（需要 `7-Zip`）：
  ```powershell
  python -B -X utf8 tools/package_releases.py
  ```
