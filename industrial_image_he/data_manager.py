"""
数据版本管理器 - 用于管理实验数据的版本控制
"""
import os
import json
import hashlib
import shutil
from datetime import datetime
from pathlib import Path


class DataManager:
    """数据管理器 - 负责数据版本控制、备份和恢复"""

    def __init__(self, data_dir="experiment_data"):
        self.data_dir = Path(data_dir)
        self.meta_dir = self.data_dir / ".meta"
        self.backup_dir = self.data_dir / "backups"

        # 创建必要的目录
        self.meta_dir.mkdir(exist_ok=True)
        self.backup_dir.mkdir(exist_ok=True)

        # 元数据文件
        self.metadata_file = self.meta_dir / "metadata.json"

        # 初始化元数据
        self.load_metadata()

    def load_metadata(self):
        """加载元数据"""
        if self.metadata_file.exists():
            with open(self.metadata_file, 'r', encoding='utf-8') as f:
                self.metadata = json.load(f)
        else:
            self.metadata = {
                "versions": {},
                "current_version": "v0.0.0",
                "created_at": datetime.now().isoformat(),
                "last_updated": datetime.now().isoformat()
            }

    def save_metadata(self):
        """保存元数据"""
        self.metadata["last_updated"] = datetime.now().isoformat()
        with open(self.metadata_file, 'w', encoding='utf-8') as f:
            json.dump(self.metadata, f, indent=2, ensure_ascii=False)

    def calculate_checksum(self, file_path):
        """计算文件的校验和"""
        hash_sha256 = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_sha256.update(chunk)
        return hash_sha256.hexdigest()

    def create_version(self, version_name, description="", files=None):
        """创建新的数据版本"""
        if version_name in self.metadata["versions"]:
            raise ValueError(f"版本 {version_name} 已存在")

        # 获取所有数据文件
        data_files = []
        if files:
            data_files = [Path(f) for f in files]
        else:
            for ext in ['*.jpg', '*.png', '*.bmp', '*.npy', '*.csv', '*.json']:
                data_files.extend(list(self.data_dir.glob(ext)))

        # 计算每个文件的校验和
        file_info = {}
        for file_path in data_files:
            if file_path.is_file():
                checksum = self.calculate_checksum(file_path)
                relative_path = str(file_path.relative_to(self.data_dir))
                file_info[relative_path] = {
                    "checksum": checksum,
                    "size": file_path.stat().st_size,
                    "modified": datetime.fromtimestamp(file_path.stat().st_mtime).isoformat()
                }

        # 创建版本记录
        self.metadata["versions"][version_name] = {
            "description": description,
            "created_at": datetime.now().isoformat(),
            "files": file_info,
            "file_count": len(file_info)
        }

        # 更新当前版本
        self.metadata["current_version"] = version_name

        # 保存元数据
        self.save_metadata()

        print(f"✓ 创建版本 {version_name}，包含 {len(file_info)} 个文件")
        return version_name

    def list_versions(self):
        """列出所有版本"""
        print("数据版本列表:")
        print("-" * 50)
        for version, info in self.metadata["versions"].items():
            current_mark = " (当前)" if version == self.metadata["current_version"] else ""
            print(f"{version}{current_mark}: {info['description']}")
            print(f"  创建时间: {info['created_at']}")
            print(f"  文件数量: {info['file_count']}")
            print()

    def validate_version(self, version_name):
        """验证版本的完整性"""
        if version_name not in self.metadata["versions"]:
            raise ValueError(f"版本 {version_name} 不存在")

        version_info = self.metadata["versions"][version_name]
        print(f"验证版本 {version_name} 的完整性...")

        all_valid = True
        for relative_path, file_meta in version_info["files"].items():
            file_path = self.data_dir / relative_path

            if not file_path.exists():
                print(f"✗ 文件缺失: {relative_path}")
                all_valid = False
                continue

            # 计算当前文件的校验和
            current_checksum = self.calculate_checksum(file_path)

            if current_checksum != file_meta["checksum"]:
                print(f"✗ 文件损坏: {relative_path}")
                print(f"  期望校验和: {file_meta['checksum']}")
                print(f"  当前校验和: {current_checksum}")
                all_valid = False
            else:
                print(f"✓ 文件正常: {relative_path}")

        if all_valid:
            print(f"\n✓ 版本 {version_name} 完整性验证通过")
        else:
            print(f"\n✗ 版本 {version_name} 完整性验证失败")

        return all_valid

    def backup_version(self, version_name, backup_name=None):
        """备份特定版本"""
        if backup_name is None:
            backup_name = f"{version_name}_backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        backup_path = self.backup_dir / backup_name
        backup_path.mkdir(exist_ok=True)

        # 获取该版本的所有文件
        if version_name not in self.metadata["versions"]:
            raise ValueError(f"版本 {version_name} 不存在")

        version_info = self.metadata["versions"][version_name]

        for relative_path in version_info["files"].keys():
            src_path = self.data_dir / relative_path
            dst_path = backup_path / relative_path
            dst_path.parent.mkdir(parents=True, exist_ok=True)

            if src_path.exists():
                shutil.copy2(src_path, dst_path)

        print(f"✓ 版本 {version_name} 已备份到 {backup_path}")
        return str(backup_path)

    def restore_version(self, backup_name):
        """从备份恢复数据"""
        backup_path = self.backup_dir / backup_name

        if not backup_path.exists():
            raise ValueError(f"备份 {backup_name} 不存在")

        # 清空当前数据目录（除了.meta和backups）
        for item in self.data_dir.iterdir():
            if item.name not in ['.meta', 'backups']:
                if item.is_file():
                    item.unlink()
                elif item.is_dir():
                    shutil.rmtree(item)

        # 从备份恢复文件
        for src_path in backup_path.rglob('*'):
            if src_path.is_file():
                rel_path = src_path.relative_to(backup_path)
                dst_path = self.data_dir / rel_path
                dst_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_path, dst_path)

        print(f"✓ 从备份 {backup_name} 恢复数据完成")

    def cleanup_old_backups(self, keep_count=5):
        """清理旧备份，保留最新的几个"""
        backups = sorted([b for b in self.backup_dir.iterdir() if b.is_dir()],
                         key=lambda x: x.stat().st_ctime, reverse=True)

        for backup in backups[keep_count:]:
            shutil.rmtree(backup)
            print(f"已删除旧备份: {backup.name}")

        print(f"保留了最近 {keep_count} 个备份")


def main():
    """主函数 - 演示数据管理功能"""
    print("数据版本管理系统")
    print("="*40)

    dm = DataManager()

    while True:
        print("\n请选择操作:")
        print("1. 列出所有版本")
        print("2. 创建新版本")
        print("3. 验证版本完整性")
        print("4. 备份版本")
        print("5. 恢复备份")
        print("6. 清理旧备份")
        print("0. 退出")

        choice = input("\n请输入选择 (0-6): ").strip()

        if choice == "0":
            break
        elif choice == "1":
            dm.list_versions()
        elif choice == "2":
            version_name = input("版本名称: ").strip()
            description = input("版本描述: ").strip()
            dm.create_version(version_name, description)
        elif choice == "3":
            version_name = input("要验证的版本: ").strip()
            dm.validate_version(version_name)
        elif choice == "4":
            version_name = input("要备份的版本: ").strip()
            backup_name = input("备份名称 (回车使用默认): ").strip() or None
            dm.backup_version(version_name, backup_name)
        elif choice == "5":
            backup_name = input("备份名称: ").strip()
            dm.restore_version(backup_name)
        elif choice == "6":
            keep_count = input("保留备份数量 (默认5): ").strip()
            keep_count = int(keep_count) if keep_count.isdigit() else 5
            dm.cleanup_old_backups(keep_count)
        else:
            print("无效选择，请重试")


if __name__ == "__main__":
    main()