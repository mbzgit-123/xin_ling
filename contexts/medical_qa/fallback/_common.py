# -*- coding: utf-8 -*-
"""fallback 包公共路径：定位项目根目录（contexts/ 的上一级），供读取 dict/ 词典等资源。"""
import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
