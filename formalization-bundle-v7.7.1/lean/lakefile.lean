import Lake
open Lake DSL

package «GrapheneMemcomputing» where
  version := v!"0.1.0"

require mathlib from git
  "https://github.com/leanprover-community/mathlib4" @ "v4.37.1"

@[default_target]
lean_lib GrapheneMemcomputing

lean_lib KVTileBounds
lean_lib TwoPoolTTFT
lean_lib DCDCLosses
lean_lib HammingSECDED
lean_lib BarronDriveBound
lean_lib AreaAdditivity
lean_lib MACTileCount
