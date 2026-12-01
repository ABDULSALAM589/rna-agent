"""Dependency-free interactive PDB coordinate viewer for Streamlit."""

from __future__ import annotations

import json
from uuid import uuid4

import streamlit.components.v1 as components


COLORS = {
    "C": "#94a3b8", "N": "#60a5fa", "O": "#fb7185", "P": "#fbbf24",
    "S": "#fde047", "H": "#e2e8f0",
}


def extract_atoms(pdb_text: str, max_atoms: int = 2500) -> list[dict]:
    atoms = []
    for line in pdb_text.splitlines():
        if line[:6].strip() not in {"ATOM", "HETATM"} or len(line) < 54:
            continue
        try:
            x, y, z = float(line[30:38]), float(line[38:46]), float(line[46:54])
        except ValueError:
            continue
        element = (line[76:78].strip() if len(line) >= 78 else line[12:16].strip()[:1]).upper()
        atoms.append({"x": x, "y": y, "z": z, "color": COLORS.get(element, "#a78bfa")})
    if len(atoms) > max_atoms:
        step = max(1, len(atoms) // max_atoms)
        atoms = atoms[::step][:max_atoms]
    return atoms


def render_structure_viewer(pdb_text: str, *, height: int = 430) -> None:
    atoms = extract_atoms(pdb_text)
    if not atoms:
        return
    canvas_id = f"rna3d-{uuid4().hex}"
    data = json.dumps(atoms, separators=(",", ":"))
    components.html(
        f"""
        <div style="height:{height - 8}px;background:#07111f;border:1px solid rgba(148,183,217,.2);border-radius:14px;overflow:hidden;position:relative">
          <canvas id="{canvas_id}" style="width:100%;height:100%;cursor:grab"></canvas>
          <div style="position:absolute;left:14px;top:12px;color:#91a7bd;font:12px system-ui">Drag to rotate · Scroll to zoom · {len(atoms)} atoms</div>
        </div>
        <script>
        (() => {{
          const atoms = {data}; const canvas = document.getElementById('{canvas_id}');
          const ctx = canvas.getContext('2d'); let ax=-0.35, ay=0.55, zoom=1, drag=false, px=0, py=0;
          function size() {{ const d=devicePixelRatio||1; canvas.width=canvas.clientWidth*d; canvas.height=canvas.clientHeight*d; ctx.setTransform(d,0,0,d,0,0); }}
          const cx=atoms.reduce((s,a)=>s+a.x,0)/atoms.length, cy=atoms.reduce((s,a)=>s+a.y,0)/atoms.length, cz=atoms.reduce((s,a)=>s+a.z,0)/atoms.length;
          const span=Math.max(...atoms.map(a=>Math.hypot(a.x-cx,a.y-cy,a.z-cz)),1);
          function project(a) {{ let x=a.x-cx,y=a.y-cy,z=a.z-cz; let x1=x*Math.cos(ay)+z*Math.sin(ay), z1=-x*Math.sin(ay)+z*Math.cos(ay); let y1=y*Math.cos(ax)-z1*Math.sin(ax), z2=y*Math.sin(ax)+z1*Math.cos(ax); const s=Math.min(canvas.clientWidth,canvas.clientHeight)*0.38/span*zoom; return {{x:canvas.clientWidth/2+x1*s,y:canvas.clientHeight/2-y1*s,z:z2,c:a.color}}; }}
          function draw() {{ size(); ctx.clearRect(0,0,canvas.clientWidth,canvas.clientHeight); const projected=atoms.map(project); const points=[...projected].sort((a,b)=>a.z-b.z); ctx.lineWidth=1.2; ctx.strokeStyle='rgba(56,189,248,.22)'; ctx.beginPath(); projected.forEach((a,i)=>i?ctx.lineTo(a.x,a.y):ctx.moveTo(a.x,a.y)); ctx.stroke(); points.forEach(a=>{{const r=Math.max(1.7,3.2+a.z/span);ctx.fillStyle=a.c;ctx.globalAlpha=.88;ctx.beginPath();ctx.arc(a.x,a.y,r,0,Math.PI*2);ctx.fill();}});ctx.globalAlpha=1; }}
          canvas.onpointerdown=e=>{{drag=true;px=e.clientX;py=e.clientY;canvas.setPointerCapture(e.pointerId)}};
          canvas.onpointermove=e=>{{if(!drag)return;ay+=(e.clientX-px)*.01;ax+=(e.clientY-py)*.01;px=e.clientX;py=e.clientY;draw()}};
          canvas.onpointerup=()=>drag=false; canvas.onwheel=e=>{{e.preventDefault();zoom=Math.max(.25,Math.min(5,zoom*(e.deltaY>0?.9:1.1)));draw()}};
          new ResizeObserver(draw).observe(canvas); draw();
        }})();
        </script>
        """,
        height=height,
    )
