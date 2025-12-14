"""
Pytest 配置文件
提供共用的 fixtures 和設定
"""
import pytest
import sys
from pathlib import Path

# 將父目錄加入 Python 路徑
parent_dir = Path(__file__).parent.parent
sys.path.insert(0, str(parent_dir))
