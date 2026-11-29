import json, numpy as np, clrs
sampler, spec = clrs.build_sampler('insertion_sort', num_samples=16, seed=42, length=8, track_max_steps=True)
b = sampler.next()
ins={x.name:x.data for x in b.features.inputs}; hints={x.name:x.data for x in b.features.hints}; outs={x.name:x.data for x in b.outputs}
assert set(ins)=={'pos','key'}
assert set(hints)=={'pred_h','i','j'}
assert set(outs)=={'pred'}
assert hints['pred_h'].shape == (8,16,8)
assert np.allclose(hints['pred_h'][0], np.eye(8)[:,None,:])
idx=np.arange(16)
assert np.array_equal(hints['pred_h'][-1,idx], outs['pred'])
keys=ins['key'].T
pred=hints['pred_h'].transpose(1,0,2)
arr=np.take_along_axis(np.broadcast_to(keys[:,None,:],pred.shape),pred,axis=2)
assert np.all(arr[:,-1,:-1] <= arr[:,-1,1:])
print(json.dumps({'clrs_version':'2.0.3','inputs':{k:list(v.shape) for k,v in ins.items()},'hints':{k:list(v.shape) for k,v in hints.items()},'outputs':{k:list(v.shape) for k,v in outs.items()},'lengths':np.unique(b.features.lengths).tolist(),'terminal_exact':True}))
