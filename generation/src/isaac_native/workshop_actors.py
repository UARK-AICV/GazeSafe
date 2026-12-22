import numpy as np

def apply_ur10_visual_finish(stage, root_path):
 """Set metal/plastic response on the CAD's existing material regions.

 Retains imported CAD diffuse colors, face groups, meshes and normals. Edits
 only visual MDL shader roughness/metallicity; no transform, collision, mass
 or joint changes. These are rendering values, not measured material data.
 """
 from pxr import Usd,UsdShade,Sdf
 records=[]
 for prim in Usd.PrimRange(stage.GetPrimAtPath(root_path)):
  if '/visuals/' not in str(prim.GetPath()) or not prim.IsA(UsdShade.Shader):continue
  shader=UsdShade.Shader(prim);diffuse=shader.GetInput('diffuse_color_constant')
  if not diffuse or diffuse.Get() is None:continue
  color=np.asarray(diffuse.Get(),dtype=float)
  blue=color[2]-color[0]>.12
  aluminium=not blue and np.ptp(color)<.05 and float(color.max())>.35
  metallic,roughness=(0.,.40) if blue else (.85,.26) if aluminium else (.15,.40)
  shader.CreateInput('metallic_constant',Sdf.ValueTypeNames.Float).Set(metallic)
  shader.CreateInput('reflection_roughness_constant',Sdf.ValueTypeNames.Float).Set(roughness)
  records.append(dict(shader=str(prim.GetPath()),cad_diffuse_color=color.tolist(),
                      surface='blue_polymer' if blue else 'aluminium' if aluminium else 'dark_trim',
                      metallic=metallic,roughness=roughness))
 return records
