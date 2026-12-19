"use strict";
function classify(text, weights) {
  const counts = new Map();
  let negate = false;
  for (const word of text.toLowerCase().replaceAll("’","'").match(/[a-z]+(?:'[a-z]+)?|[.!?,;:]/g) || []) {
    if (weights.neg.includes(word) || word.endsWith("n't")) negate = true;
    else if (/^[.!?,;:]$/.test(word)) negate = false;
    else if (!weights.stop.includes(word)) {
      const term = negate ? "not_" + word : word;
      negate = false;
      if (Object.hasOwn(weights.idf,term)) counts.set(term,(counts.get(term)||0)+1);
    }
  }
  const vector = Array.from(counts, ([k,v]) => [k,(1+Math.log(v))*weights.idf[k]]);
  const norm = Math.sqrt(vector.reduce((s,[,v])=>s+v*v,0)) || 1;
  const scores = Object.entries(weights.centers).map(([name,center])=>[
    name,vector.reduce((s,[k,v])=>s+(Object.hasOwn(center,k)?center[k]:0)*v/norm,0)
  ]).sort((a,b)=>b[1]-a[1]);
  const [[best,first],[,second]] = scores;
  const label = first < weights.minimum || first-second < weights.margin ? "uncertain" : best;
  return {label,scores,matched:[...counts.keys()].sort()};
}

const byId = id => document.getElementById(id);
function update() {
  const result = classify(byId("passage").value,model);
  byId("label").textContent = result.label;
  byId("terms").textContent = result.matched.join(", ") || "No known terms";
  byId("scores").replaceChildren();
  for (const [name,score] of result.scores) {
    const row = document.createElement("div");
    row.className = "score";
    const title = document.createElement("span");
    title.textContent = name;
    const bar = document.createElement("progress");
    bar.setAttribute("aria-label",name);
    bar.value = score;
    const number = document.createElement("span");
    number.textContent = score.toFixed(3);
    row.append(title,bar,number);
    byId("scores").append(row);
  }
}
byId("passage").oninput = byId("run").onclick = update;
byId("clear").onclick = () => {byId("passage").value="";update();byId("passage").focus();};
for (const button of document.querySelectorAll("[data-text]")) {
  button.onclick = () => {byId("passage").value=button.dataset.text;update();};
}
update();
