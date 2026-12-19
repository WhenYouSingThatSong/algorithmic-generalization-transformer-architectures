from paired import *
import unittest
class Test(unittest.TestCase):
    def test_truth(self):
        for name in ['id','sparse512','joint32','depth48','degree10','depth64']:
            for L in refs(name)[:2]:
                k,s,h,b,v,z,gap,ext=L
                a=np.insert(np.concatenate([z,np.tile(z[-1],(ext,1))]),s,b,axis=1)
                if name=='depth64':
                    self.assertTrue(z.max()>=144)
                    with self.assertRaises(AssertionError):calc(L,a)
                    a=a.clip(max=143)
                c=calc(L,a)
                self.assertEqual(c['dec']-c['hit'],c['oov'])
                self.assertEqual(c['n'],c['long_H100'])
                self.assertEqual(c['H'],c['H12'])
                revisions=(np.diff(z.astype(np.int32),axis=0)<0)&(z[:-1]>=0)
                self.assertEqual(c['rev'],int(revisions.sum()))
                self.assertEqual(c['revok'],int((revisions&(z[1:]<144)).sum()))
                self.assertEqual(c['relapse'],0)
    def test_flips(self):
        L=refs('sparse')[0]
        k,s,h,b,v,z,gap,ext=L
        a=np.insert(np.concatenate([z,np.tile(z[-1],(ext,1))]),s,b,axis=1)
        i,j,l=np.where(v)[0][:3]
        a[h-1,i]=-1;a[h:,j]=-1;a[h+3,i]=-1;a[h,l]=-1
        c=calc(L,a)
        self.assertEqual([c[k] for k in 'everback everlost gained lost relapse miss'.split()],[1,2,1,1,1,1])
        self.assertEqual(c['long_H100'],c['n']-1)
    def test_first(self):
        y=np.array([[8]*4,[7]*4,[6]*4])
        a=np.array([[7]*4,[7,9,7,8],[8,6,6,7]])
        d=np.array([[9,7,7,7],[8,7,7,8],[6,8,7,7]])
        c=order(a,d,y,np.zeros(4,int),np.full(4,2),np.arange(4))
        self.assertEqual([c['any_'+k] for k in ('D1','D3','both','neither','D1_unchanged','D3_unchanged')],[1]*6)
        self.assertEqual(c['same_start'],3)
if __name__=='__main__':unittest.main()
