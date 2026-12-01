"""A small self-contained HTML page (no Gradio) that calls the JSON API."""
from __future__ import annotations

import html

from app.constants import DISCLAIMER

INDEX_HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>FAU-Net Kidney CT Segmentation</title>
<style>
body{font-family:system-ui,Segoe UI,Arial,sans-serif;margin:0;background:#f4f6f8;color:#1b2430}
main{max-width:980px;margin:0 auto;padding:24px}
h1{font-size:1.5rem;margin:0 0 4px}
.warn{background:#fff4e5;border:1px solid #f0b866;padding:10px 14px;border-radius:8px;margin:14px 0;font-size:.9rem}
.card{background:#fff;border-radius:10px;padding:16px;box-shadow:0 1px 3px rgba(0,0,0,.1);margin-bottom:16px}
.row{display:flex;gap:12px;flex-wrap:wrap;align-items:center}
button{background:#1f6feb;color:#fff;border:0;padding:10px 18px;border-radius:8px;font-size:1rem;cursor:pointer}
button:disabled{background:#9ab8ec;cursor:wait}
.imgs{display:flex;gap:16px;flex-wrap:wrap}
.imgs figure{margin:0}
.imgs img{width:384px;max-width:100%;image-rendering:pixelated;background:#000;border-radius:6px}
table{border-collapse:collapse;margin-top:8px}
td,th{border:1px solid #d5dbe3;padding:6px 12px;text-align:left}
.sw{display:inline-block;width:12px;height:12px;border-radius:2px;margin-right:6px;vertical-align:middle}
#err{color:#b00020;margin-top:10px;white-space:pre-wrap}
.muted{color:#5b6675;font-size:.85rem}
</style></head><body><main>
<h1>FAU-Net Kidney CT Segmentation</h1>
<div class="muted">Upload one windowed 2D CT slice (PNG/JPG). The model marks kidney, tumor and cyst.</div>
<div class="warn"><b>Disclaimer:</b> __DISCLAIMER__</div>
<div class="card">
 <div class="row">
  <label>Model <select id="model"></select></label>
  <input type="file" id="file" accept="image/png,image/jpeg">
  <button id="go">Segment</button>
 </div>
 <div id="err"></div>
</div>
<div class="card" id="out" hidden>
 <div class="imgs">
  <figure><img id="orig" alt="input"><figcaption class="muted">Input</figcaption></figure>
  <figure><img id="ov" alt="overlay"><figcaption class="muted">Segmentation overlay</figcaption></figure>
 </div>
 <p class="muted"><span class="sw" style="background:#3b82f6"></span>Kidney
  <span class="sw" style="background:#facc15;margin-left:12px"></span>Tumor
  <span class="sw" style="background:#ef4444;margin-left:12px"></span>Cyst</p>
 <table><thead><tr><th>Class</th><th>Found</th><th>Pixels</th><th>% of slice</th></tr></thead><tbody id="rows"></tbody></table>
 <p class="muted" id="time"></p>
</div>
<script>
const $=id=>document.getElementById(id);
function td(tr,t){const c=document.createElement('td');c.textContent=t;tr.appendChild(c);}
const LABELS={
  fau_resnet34:'v4 - FAU-ResNet34 (default)',
  v3:'v3 - ResNet34-UNet',
  full_v2:'v2 - FAU-Net (retrained)',
  full_cos:'v1 - FAU-Net (paper replication)',
  baseline_cos:'Ablation - U-Net baseline',
  cca_cos:'Ablation - U-Net + CCA',
  cca_mff_cos:'Ablation - U-Net + CCA + MFF'
};
const label=m=>LABELS[m]||m;
async function loadModels(){
  try{
    const r=await fetch('/models');const j=await r.json();
    const sel=$('model');
    (j.models||[]).forEach(m=>{const o=document.createElement('option');o.value=m;o.textContent=label(m);if(m===(j.models.includes('fau_resnet34')?'fau_resnet34':j.default))o.selected=true;sel.appendChild(o);});
    if(!(j.models||[]).length)$('err').textContent='No models loaded on the server.';
  }catch(e){$('err').textContent='Could not reach /models: '+e;}
}
$('file').addEventListener('change',()=>{
  const f=$('file').files[0];
  if(f){$('orig').src=URL.createObjectURL(f);$('out').hidden=false;$('ov').removeAttribute('src');$('rows').replaceChildren();$('time').textContent='';}
});
$('go').addEventListener('click',async()=>{
  const f=$('file').files[0];
  $('err').textContent='';
  if(!f){$('err').textContent='Choose an image first.';return;}
  const fd=new FormData();fd.append('image',f);fd.append('model',$('model').value);
  $('go').disabled=true;
  try{
    const r=await fetch('/predict',{method:'POST',body:fd});
    const j=await r.json();
    if(!r.ok){
      const d=j.detail;
      throw new Error(typeof d==='string'?d:JSON.stringify(d));
    }
    $('out').hidden=false;
    $('ov').src='data:image/png;base64,'+j.overlay_png;
    const body=$('rows');body.replaceChildren();
    Object.entries(j.classes).forEach(([name,s])=>{
      const tr=document.createElement('tr');
      td(tr,name);td(tr,s.found?'yes':'no');td(tr,String(s.pixels));td(tr,s.percent_of_slice.toFixed(2)+' %');
      body.appendChild(tr);
    });
    $('time').textContent='Model: '+label(j.model_name)+' | Time: '+j.processing_time;
  }catch(e){$('err').textContent='Error: '+e.message;}
  finally{$('go').disabled=false;}
});
loadModels();
</script>
</main></body></html>
"""


def render_index() -> str:
    return INDEX_HTML.replace("__DISCLAIMER__", html.escape(DISCLAIMER))
