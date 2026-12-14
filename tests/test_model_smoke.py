import torch
from channel_interpretation.model import build_model
from channel_interpretation.losses import multiclass_dice_loss

def test_final_six_class_forward_backward():
    torch.set_num_threads(2)
    model=build_model({'model':{'in_channels':5,'num_unit_classes':6,'num_boundary_classes':3,'base_channels':8,'dropout':.2,'normalization':'batch'}})
    for p in model.boundary_head.parameters():p.requires_grad_(False)
    x=torch.randn(2,5,144,256);target=torch.full((2,144,256),255,dtype=torch.long)
    target[:,:136,:]=torch.randint(0,6,(2,136,256))
    logits=model(x)['unit_logits'];assert logits.shape==(2,6,144,256)
    loss=torch.nn.functional.cross_entropy(logits,target,ignore_index=255)+multiclass_dice_loss(logits,target)
    loss.backward();assert torch.isfinite(loss)
    assert model.unit_head.weight.grad is not None
    assert all(p.grad is None for p in model.boundary_head.parameters())
