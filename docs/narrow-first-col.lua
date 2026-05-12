-- Lua filter: only adjust 2-column tables (notation table)
-- Leave 3-column tables (parameter tables) untouched
function Table(tbl)
  if tbl.colspecs and #tbl.colspecs == 2 then
    tbl.colspecs[1] = {tbl.colspecs[1][1], 0.15}
    tbl.colspecs[2] = {tbl.colspecs[2][1], 0.85}
  end
  return tbl
end
