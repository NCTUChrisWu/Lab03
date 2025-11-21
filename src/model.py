# src/model.py
import torch
import torch.nn as nn
import timm

def create_model(model_name, num_classes, pretrained=True):

    # 建立模型並指定分類類別數
    model = timm.create_model(
        model_name,
        pretrained=pretrained,
        num_classes=num_classes
    )
    return model


def count_parameters(model):
    """
    小工具：統計需要訓練的參數量（M parameters）
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
