# #模型下载
# from modelscope import snapshot_download
#
# model_dir = snapshot_download('Qwen/Qwen3-0.6B',local_dir="model")
#
#
#
from modelscope.msdatasets import MsDataset
ds =  MsDataset.load('Moemuu/Muice-Dataset', subset_name='default', split='train',data_dir='data/Muice-Dataset')
ds =  MsDataset.load('Moemuu/Muice-Dataset', subset_name='default', split='test',data_dir='test/Muice-Dataset')
