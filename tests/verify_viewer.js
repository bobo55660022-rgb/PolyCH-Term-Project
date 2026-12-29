// Render every selector state in an isolated DOM stub, without network or a package install.
const fs = require('node:fs'), vm = require('node:vm'), assert = require('node:assert/strict');
const html = fs.readFileSync(process.argv[2]||'out/PolyCH.html','utf8');
const ctx = new Proxy({createImageData:(n,m)=>({data:new Uint8ClampedArray(n*m*4)})},
    {get:(obj,k)=>obj[k]||(()=>{})});
const elements = {};
for(const [,key] of html.matchAll(/id="([^"]+)"/g)){
  elements[key] = {value:'',clientWidth:340,getContext:()=>ctx,options:[],add(o){this.options.push(o)}};
}
elements.metric.value = 'sigma';
const scope = {document:{getElementById:k=>elements[k]},window:{addEventListener:()=>{}},
    atob,Option:class{constructor(label,value){this.value=value}},clearInterval,setInterval};
vm.runInNewContext(html.split('<script>')[1].split('</script>')[0],scope);
assert.equal(elements.case.options.length,26);
for(const o of elements.case.options){
    elements.case.value=o.value;
    elements.case.onchange();
    assert.doesNotMatch(elements.methods.innerHTML,/NaN|undefined|Infinity/);
    assert.equal(elements.methods.innerHTML.match(/<tr>/g).length,7);
}
for(const metric of ['F','sigma','length','euler','edges']){
    elements.metric.value=metric;
    for(let i=0;i<=elements.time.max;i++){
        elements.time.value=i;
        elements.time.oninput();
        assert.doesNotMatch(elements.reading.textContent,/NaN|undefined/);
    }
}
console.log('Verified 26 cases, 7 markers, 5 curves,',elements.time.max+1,'frames');
