"""Run after unpacking the summary CSV files. Standalone offline HTML."""
from pathlib import Path
import csv,json
from collections import defaultdict
root=Path(__file__).resolve().parent
def table(name):
    with (root/'tables'/f'{name}.csv').open(encoding='utf-8') as f:
        return list(csv.DictReader(f))
data=defaultdict(list)
sim=defaultdict(list)
for row in table('examples'):
    data[row['case']].append(row)
for row in table('sample_cos'):
    sim[row['case']].append(list(map(float,row['cosines'].split())))
var={r['case']:float(r['fraction']) for r in table('projection')}
art="""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>同一个位置，逐轮看｜PLAN-015</title>
<style>
body{font:16px/1.65 system-ui,'Microsoft YaHei',sans-serif;max-width:1060px;margin:2em auto;background:#fafaf8;color:#192f39;padding:0 20px}small,p{color:#475865}select{padding:.6em;max-width:100%;color:#123;font:inherit}h1{font-size:26px;margin:0}h2{font-size:18px;margin:0}section{background:white;border:1px solid #dae1df;padding:14px;margin:15px 0;border-radius:8px}svg{display:block;width:100%;height:auto}svg text{fill:#465861;font-size:15px}#row{min-height:2em;font-variant-numeric:tabular-nums}.pair{display:grid;grid-template-columns:1fr 1fr;gap:15px}@media(max-width:700px){.pair{display:block}}input{width:100%}b{color:#b74e28}em{font-style:normal;color:#11776f}
</style><small>PLAN-015　/　081　·　仅常规 C　·　CPU 自由展开</small><h1>同一个位置，逐轮看</h1>
<p>每条线只代表一道题的一个位置。图任务从参考结果固定后开始，Poly 展示等号位置的中间读出。颜色标记输出与参考值的关系，不评价隐藏向量本身。</p>
<select id="choice"></select><div id="label"></div>
<section><h2><em>读出吻合</em>　<b>读出偏离</b></h2><div id="lines"></div>
<input aria-label="选择观察轮次" id="slider" type="range" min="0"><div id="row"></div></section>
<div class="pair"><section><h2 id="pc"></h2><div id="plot"></div><small>每条轨迹各自拟合二维投影，坐标不能跨样本比较。黑圈对应所选轮次。</small></section>
<section><h2>前 16 个观察点的两两余弦相似度</h2><div id="heat"></div><small>行列均按时间排列，深色更相似。色标按本图范围展开，请同时看数值。悬停查看对应轮次。</small></section></div>
<p id="hint"></p>
<script>const [data,sim,fraction]=DATA;
const el=x=>document.getElementById(x), sel=el('choice'), slider=el('slider'), fmt=x=>Number(x).toFixed(4);
const tags={held:'一直吻合',returned:'回正后保持',relapse:'回正又偏离',unreturned:'窗口内未回正',EQ:'等号位置'};
const color=d=>d.ref==d.pred?'#11776f':'#bf4c21';
const wrap=(w,h,s)=>'<svg viewBox="0 0 '+w+' '+h+'">'+s+'</svg>';
function line(x1,y1,x2,y2,stroke){return '<line x1="'+x1+'" y1="'+y1+'" x2="'+x2+'" y2="'+y2+'" stroke="'+stroke+'" stroke-width="1.5"/>'}
function txt(x,y,v){return '<text x="'+x+'" y="'+y+'">'+v+'</text>'}
function dot(x,y,r,c,title){return '<circle cx="'+x+'" cy="'+y+'" r="'+r+'" fill="'+c+'"><title>'+title+'</title></circle>'}
function render(){
 const k=sel.value, a=data[k], n=a.length, j=+slider.value;
 const scale=(v,lo,hi,x,w)=>x+w*(v-lo)/(hi-lo||1), X=i=>125+820*i/(n-1);
 let l=''; for (let [p,key,name] of [[0,'p_ref','参考值概率'],[1,'step','向量更新量'],[2,'norm','向量范数']]){
 const off=22+p*105, start=key=='step'?1:0, vals=a.slice(start).map(d=>+d[key]), lo=p==2?Math.min(...vals):0, hi=p?Math.max(...vals):1;
 const Y=i=>scale(+a[i][key],lo,hi,off+70,-70);
 l+=txt(0,off+35,name)+txt(0,off+56,lo.toFixed(2)+'–'+hi.toFixed(2))+line(125,off+70,945,off+70,'#dce6e7');
 for(let i=start;i<n;i++){if(i>start)l+=line(X(i-1),Y(i-1),X(i),Y(i),'#adbcbb');l+=dot(X(i),Y(i),i==j?5:3,color(a[i]),a[i].r+' 轮　'+fmt(a[i][key]))}}
 l+=line(X(j),6,X(j),310,'#172326');for(let i=0;i<n;i+=Math.ceil((n-1)/10))l+=txt(X(i)-4,325,a[i].r);
 el('lines').innerHTML=wrap(980,340,l);const d=a[j];
 el('row').textContent='轮次 '+d.r+'　参考 '+d.ref+'　读出 '+d.pred+'　参考值概率 '+fmt(d.p_ref)+'　相邻轮余弦 '+(j?fmt(d.cos):'—')+(d.kind=='EQ'?'　所选头峰值位置 ':'　读错的入邻居数 ')+d.local;
 let coords=['pc1','pc2'].map(key=>a.map(d=>+d[key])),span=Math.max(...coords.map(v=>Math.max(...v)-Math.min(...v)),1e-9);
 let pts=coords.map(v=>v.map(x=>200+(x-(Math.min(...v)+Math.max(...v))/2)*340/span));
 let [x,y]=pts,b='';for(let i=0;i<n;i++){if(i)b+=line(x[i-1],y[i-1],x[i],y[i],'#bbc6c8');b+=dot(x[i],y[i],4,color(a[i]),a[i].r+' 轮')}
 el('plot').innerHTML=wrap(400,400,b+'<circle cx="'+x[j]+'" cy="'+y[j]+'" r="8" stroke="black" stroke-width="2" fill="none"/>');
 el('pc').textContent='主成分投影　解释 '+(100*fraction[k]).toFixed(1)+'% 方差';
 let z=sim[k], mn=Math.min(...z.flat()), g='';
 z.forEach((arr,u)=>arr.forEach((v,i)=>{let intensity=scale(v,mn,1,.05,1);g+='<rect x="'+(25+i*22)+'" y="'+(20+u*22)+'" width="21" height="21" fill="#0a6c68" opacity="'+intensity+'"><title>'+a[u].r+' × '+a[i].r+' 轮　'+v+'</title></rect>'}));
 el('heat').innerHTML=wrap(400,400,g+txt(22,392,'最低 '+mn+'　最高 1'));
 el('label').textContent=k.startsWith('Poly')?'模多项式 · 种子 19 · 长度 32 · 测试第 0 批第 30 号题':({sparse:'随机稀疏图',depth20:'深度 20 分层图',dag:'模 23 加法 DAG'}[k.split('_')[0]]+' · 种子 42 · 图 '+k.split('_')[2]+' · 节点 '+k.split('_')[3]);
 el('hint').textContent=k.startsWith('Poly')?'第 1–31 轮以相同步数的参考余数作比较，第 32 轮为终答。注意力峰值只取选定头。':k.startsWith('dag')?'DAG 仅比较数值字段，23 及以上表示非数字标记。':'Bellman–Ford 使用跨轮 h，概率只取距离头。未达显示为 −1。';
}
for(let k of Object.keys(data))sel.add(new Option(k+'　'+tags[data[k][0].kind],k));
sel.value='sparse_42_8000002_1';
sel.onchange=()=>{let a=data[sel.value];slider.max=a.length-1;slider.value=Math.max(0,a.findIndex(d=>d.pred!=d.ref));render()};
slider.oninput=render;sel.onchange();
</script></html>"""
assert set(sim)==set(data)==set(var)
(root/'轨迹.html').write_text(art.replace('=DATA;', '='+json.dumps([data,sim,var],separators=(',',':'))+';'),encoding='utf8')
