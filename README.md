# 使用方法

1. 解压压缩包
2. 导入皮肤本体
3. 迁移物理和表情数据：
   - 复制json（示例：Lily-7900.json）到 基米包根目录\Launcher\App\Data\Runtime\Native\SponsorPose\pose-retarget 文件夹下
   - 复制bin（示例：lily-morph.bin）到 基米包根目录\Launcher\App\Data\Runtime\Native\SponsorPose\pose-retarget\expressions 文件夹下
   - 向目标 config.toml 追加/合并 [[profiles]]（file + 精确 sha256）
   - 下载faces.tsv文件，从中找到需要的mod对应的表情，向 基米包根目录\Launcher\App\Data\Runtime\Native\SponsorPose\pose-retarget\expressions\faces.tsv 追加/合并映射（保留 CRLF 换行，勿重复，不要动共用的 events.tsv）
