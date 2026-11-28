param([string]$Path)
# Minimal GGUF header reader: prints arch metadata and a tensor-type census.
$fs = [IO.File]::OpenRead($Path); $br = New-Object IO.BinaryReader($fs)
function RStr { $n = $br.ReadUInt64(); [Text.Encoding]::UTF8.GetString($br.ReadBytes([int]$n)) }
function RVal($t) {
  switch ($t) {
    0 { $br.ReadByte() } 1 { $br.ReadSByte() } 2 { $br.ReadUInt16() } 3 { $br.ReadInt16() }
    4 { $br.ReadUInt32() } 5 { $br.ReadInt32() } 6 { $br.ReadSingle() } 7 { $br.ReadBoolean() }
    8 { RStr } 10 { $br.ReadUInt64() } 11 { $br.ReadInt64() } 12 { $br.ReadDouble() }
    9 { $et = $br.ReadUInt32(); $n = $br.ReadUInt64(); $a = @(); for ($i = 0; $i -lt $n; $i++) { $v = RVal $et; if ($i -lt 8) { $a += $v } }; if ($n -gt 8) { "[$n items] " + ($a -join ',') } else { $a -join ',' } }
  }
}
$magic = [Text.Encoding]::ASCII.GetString($br.ReadBytes(4)); $ver = $br.ReadUInt32()
$nt = $br.ReadUInt64(); $nkv = $br.ReadUInt64()
"magic=$magic v$ver tensors=$nt kv=$nkv"
for ($i = 0; $i -lt $nkv; $i++) {
  $k = RStr; $t = $br.ReadUInt32(); $v = RVal $t
  if ($k -notmatch 'tokenizer\.ggml\.(tokens|scores|token_type|merges)|chat_template') { "  $k = $v" }
}
$tn = @{0='F32';1='F16';2='Q4_0';3='Q4_1';6='Q5_0';7='Q5_1';8='Q8_0';9='Q8_1';10='Q2_K';11='Q3_K';12='Q4_K';13='Q5_K';14='Q6_K';15='Q8_K';16='IQ2_XXS';17='IQ2_XS';18='IQ3_XXS';19='IQ1_S';20='IQ4_NL';21='IQ3_S';22='IQ2_S';23='IQ4_XS';24='I8';25='I16';26='I32';27='I64';28='F64';29='IQ1_M';30='BF16';34='TQ1_0';35='TQ2_0';39='MXFP4'}
$census = @{}; $samples = @{}
for ($i = 0; $i -lt $nt; $i++) {
  $name = RStr; $nd = $br.ReadUInt32(); $dims = @(); for ($d = 0; $d -lt $nd; $d++) { $dims += $br.ReadUInt64() }
  $ty = $br.ReadUInt32(); [void]$br.ReadUInt64()
  $tname = if ($tn.ContainsKey([int]$ty)) { $tn[[int]$ty] } else { "type$ty" }
  $kind = ($name -replace 'blk\.\d+\.', 'blk.N.')
  $key = "$tname`t$kind"
  $census[$key]++; if (-not $samples.ContainsKey($key)) { $samples[$key] = ($dims -join 'x') }
}
"--- tensor types (count, type, name pattern, shape of first)"
$census.GetEnumerator() | Sort-Object Name | ForEach-Object { "{0,4}  {1}  [{2}]" -f $_.Value, $_.Name, $samples[$_.Name] }
$br.Close()
