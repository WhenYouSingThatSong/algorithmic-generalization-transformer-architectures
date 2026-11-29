from Simtransformer.simtransformer.utils import EasyDict
def cfg(n,h,l,k):
 return EasyDict(dict(hidden_size=h,num_layers=l,num_heads=k,max_seq_len=n,pos_enc_type='NoPE',resid_pdrop=.1,attn_pdrop=.1,causal_attn=False,use_bias=True,use_layer_norm=True,use_pos_layer_norm=True,layer_norm_eps=1e-5,attention_type='softmax',q_k_v_o_proj_enabled=[True]*4,use_readout_proj=True,relpos_shift=0,relpos_win_size=n,relpos_embed_size=h,relpos_q_k_enabled=[True,True]))
