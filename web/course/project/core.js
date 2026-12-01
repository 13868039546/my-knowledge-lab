/* 知识表达实验核心。纯 JavaScript，无第三方算法库；浏览器和 Node 共用。 */
(function (root) {
'use strict';
// STEP 1 数据契约
function decode(data) {
  const convert = (r, i, split) => ({id: split + '-' + i, y: data.diseases[r[2]].k,
    x: Object.fromEntries(data.features.map((f, j) => [f.k, (r[3] >> j) & 1]).concat([
      ['age', r[0] < 18 ? '未成年' : r[0] < 40 ? '18–39' : r[0] < 65 ? '40–64' : '65+'],
      ['sex', r[1] ? '男' : '女']])), age: r[0]});
  return {train: data.train.map((r,i) => convert(r,i,'train')),
    test: data.test.map((r,i) => convert(r,i,'test')),
    features: data.features.concat([{k:'age',n:'年龄段',type:'demographic'}, {k:'sex',n:'性别',type:'demographic'}]),
    labels: data.diseases.map(d => d.k)};
}
function counts(rows) {
  const c = {}; for (const r of rows) c[r.y] = (c[r.y] || 0) + 1; return c;
}
// STEP 2 知识建模与 CPT 估计。仅接收训练集。
function estimateBN(rows, features, labels, alpha = 1) {
  if (!rows.length || alpha <= 0) throw Error('训练集不能为空，平滑系数须大于 0');
  const c = counts(rows);
  const nodes = [{id:'Disease',name:'疾病类别',type:'disease',parents:[],domain:labels,
    cpt: labels.map(y => ({when:{}, value:y, p:((c[y]||0)+alpha)/(rows.length+alpha*labels.length)}))}];
  for (const f of features.filter(f => !['age','sex'].includes(f.k))) {
    const cpt = [];
    for (const y of labels) {
      const n = rows.filter(r => r.y === y && r.x[f.k] === 1).length;
      const p = (n + alpha) / ((c[y]||0) + 2*alpha);
      for (const v of [0,1]) cpt.push({when:{Disease:y},value:v,p:v?p:1-p});
    }
    nodes.push({id:f.k,name:f.n,type:f.type,parents:['Disease'],domain:[0,1],cpt});
  }
  return {name:'17 节点教学贝叶斯网络',alpha,trainingRows:rows.length,nodes};
}
// STEP 3 通用因子运算。显式存储每一行的赋值 a 与概率 p。
function validate(model) {
  const done = new Set(), ids = model.nodes.map(n=>n.id);
  if (new Set(ids).size !== ids.length) throw Error('节点 ID 重复');
  for (const n of model.nodes) {
    if (!n.domain.length || new Set(n.domain).size !== n.domain.length) throw Error('取值域非法');
    if (n.parents.some(p => !done.has(p))) throw Error('节点需按拓扑顺序排列，不能有环或缺失父节点');
    const parents = model.nodes.filter(p=>n.parents.includes(p.id));
    let assignments = [{}];
    for (const p of parents) assignments = assignments.flatMap(a=>p.domain.map(v=>({...a,[p.id]:v})));
    for (const a of assignments) {
      let sum = 0;
      for (const v of n.domain) {
        const entries = n.cpt.filter(r=>r.value===v && Object.keys(r.when).length===n.parents.length && n.parents.every(p=>r.when[p]===a[p]));
        if (entries.length!==1 || !Number.isFinite(entries[0].p) || entries[0].p<0 || entries[0].p>1) throw Error('CPT 缺行、重复或概率非法：'+n.id);
        sum += entries[0].p;
      }
      if (Math.abs(sum-1)>1e-9) throw Error('CPT 未归一化：'+n.id);
    }
    if (n.cpt.length !== assignments.length*n.domain.length) throw Error('CPT 含多余行：'+n.id);
    done.add(n.id);
  }
}
function multiply(f, g) {
  const vars = [...new Set(f.vars.concat(g.vars))], shared = f.vars.filter(v=>g.vars.includes(v));
  const rows = [];
  for (const a of f.rows) for (const b of g.rows)
    if (shared.every(v=>a.a[v]===b.a[v])) rows.push({a:{...a.a,...b.a},p:a.p*b.p});
  return {vars,rows};
}
function sumOut(f, variable) {
  const vars = f.vars.filter(v=>v!==variable), groups = new Map();
  for (const r of f.rows) {
    const a = Object.fromEntries(vars.map(v=>[v,r.a[v]])), key = JSON.stringify(a);
    if (!groups.has(key)) groups.set(key,{a,p:0}); groups.get(key).p += r.p;
  }
  return {vars,rows:[...groups.values()]};
}
// STEP 4 精确推理。限制证据 → 因子相乘 → 求和消元 → 归一化。
function infer(model, query, evidence = {}, order) {
  const nodes = model.nodes, byId = Object.fromEntries(nodes.map(n=>[n.id,n]));
  if (!byId[query]) throw Error('查询变量不存在：'+query);
  for (const [k,v] of Object.entries(evidence))
    if (!byId[k] || !byId[k].domain.includes(v)) throw Error('证据变量或取值非法：'+k);
  if (query in evidence) throw Error('查询变量已被观测，请移除该证据');
  const hidden = nodes.map(n=>n.id).filter(v=>v!==query && !(v in evidence));
  order = order || hidden;
  if (order.length!==hidden.length || new Set(order).size!==hidden.length || order.some(v=>!hidden.includes(v))) throw Error('消元顺序须恰好包含全部隐藏变量');
  let factors = nodes.map(n=>({vars:n.parents.concat(n.id).filter(v=>!(v in evidence)),
    rows:n.cpt.map(r=>({a:{...r.when,[n.id]:r.value},p:r.p}))
      .filter(r=>Object.entries(evidence).every(([k,v])=>!(k in r.a)||r.a[k]===v))
      .map(r=>({a:Object.fromEntries(Object.entries(r.a).filter(([k])=>!(k in evidence))),p:r.p}))}));
  const trace = []; let peak = Math.max(...factors.map(f=>f.rows.length));
  for (const variable of order) {
    const bucket = factors.filter(f=>f.vars.includes(variable));
    const product = bucket.reduce(multiply,{vars:[],rows:[{a:{},p:1}]});
    const result = sumOut(product,variable);
    peak = Math.max(peak,product.rows.length);
    trace.push({variable,inputScopes:bucket.map(f=>f.vars),productScope:product.vars,
      productRows:product.rows.length,result});
    factors = factors.filter(f=>!f.vars.includes(variable)).concat(result);
  }
  const final = factors.reduce(multiply,{vars:[],rows:[{a:{},p:1}]});
  const z = final.rows.reduce((s,r)=>s+r.p,0);
  if (!(z>0)) throw Error('证据联合概率为零，无法计算条件概率');
  const posterior = byId[query].domain.map(value=>({value,p:final.rows.filter(r=>r.a[query]===value).reduce((s,r)=>s+r.p,0)/z})).sort((a,b)=>b.p-a.p);
  return {posterior,z,order,trace,peak};
}
// STEP 5 信息熵与候选分裂
function entropy(rows) {
  if (!rows.length) return 0;
  return Object.values(counts(rows)).reduce((h,n)=>{const p=n/rows.length;return h-p*Math.log2(p);},0);
}
function splitScore(rows, feature) {
  const groups = {};
  for (const r of rows) (groups[r.x[feature]] ||= []).push(r);
  const weighted = Object.values(groups).reduce((s,g)=>s+g.length/rows.length*entropy(g),0);
  return {feature,groups,gain:entropy(rows)-weighted};
}
// STEP 6 ID3 与预剪枝。所有分支都满足 minLeaf 才接受分裂。
function buildTree(rows, features, options = {}, depth = 0) {
  if (!rows.length) throw Error('不能从空训练集建树');
  const {maxDepth=4,minLeaf=4,minGain=1e-9} = options;
  const dist = counts(rows), label = Object.keys(dist).sort((a,b)=>dist[b]-dist[a]||a.localeCompare(b))[0];
  const node = {label,counts:dist,n:rows.length,depth,children:null};
  if (Object.keys(dist).length===1 || depth>=maxDepth || rows.length<2*minLeaf || !features.length) return node;
  const candidates = features.map(f=>splitScore(rows,f)).filter(s=>Object.keys(s.groups).length>1 && Object.values(s.groups).every(g=>g.length>=minLeaf)).sort((a,b)=>b.gain-a.gain);
  const best = candidates[0];
  if (!best || best.gain<=minGain) return node;
  node.feature=best.feature; node.gain=best.gain; node.children={};
  for (const [v,subset] of Object.entries(best.groups))
    node.children[v]=buildTree(subset,features.filter(f=>f!==best.feature),options,depth+1);
  return node;
}
function predict(tree, x) {
  const path=[]; let node=tree, fallback=false;
  while (node.children) {
    const value=x[node.feature], child=node.children[value];
    path.push({feature:node.feature,value:value??'未知',fallback:!child});
    if (!child) {fallback=true;break;} node=child;
  }
  return {label:node.label,path,node,fallback,confidence:node.counts[node.label]/node.n};
}
// STEP 7 规则、规模与评估
function rules(tree, path=[]) {
  if (!tree.children) return [{if:path,then:tree.label,n:tree.n,confidence:tree.counts[tree.label]/tree.n,distribution:tree.counts}];
  return Object.entries(tree.children).flatMap(([v,n])=>rules(n,path.concat({feature:tree.feature,value:v})));
}
function size(tree) {
  if (!tree.children) return {nodes:1,leaves:1,depth:0};
  const s=Object.values(tree.children).map(size);
  return {nodes:1+s.reduce((a,b)=>a+b.nodes,0),leaves:s.reduce((a,b)=>a+b.leaves,0),depth:1+Math.max(...s.map(t=>t.depth))};
}
function evaluate(rows, labels, classifier) {
  const matrix=labels.map(()=>labels.map(()=>0));
  const cases=rows.map(r=>{const pred=classifier(r);matrix[labels.indexOf(r.y)][labels.indexOf(pred)]++;return {id:r.id,gold:r.y,pred,match:r.y===pred};});
  return {accuracy:cases.filter(c=>c.match).length/rows.length,matrix,labels,cases};
}
const api={decode,counts,estimateBN,validate,multiply,sumOut,infer,entropy,splitScore,buildTree,predict,rules,size,evaluate};
if (typeof module!=='undefined' && module.exports) module.exports=api;
else root.KR=api;
})(typeof window!=='undefined'?window:globalThis);
