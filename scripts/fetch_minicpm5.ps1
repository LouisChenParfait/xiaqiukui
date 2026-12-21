param([string]$dst = '')
$ErrorActionPreference = 'Continue'

# Where the small local model (the "strategist" brain) lives.
# Priority: explicit argument > HARU_LOCAL_BRAIN_MODEL > repo models/ > ~/hf_models > any drive \hf_models
if (-not $dst) {
  if ($env:HARU_LOCAL_BRAIN_MODEL) { $dst = $env:HARU_LOCAL_BRAIN_MODEL }
}
if (-not $dst) {
  $cands = @(
    (Join-Path $PSScriptRoot '..\models\MiniCPM5-1B'),
    (Join-Path $env:USERPROFILE 'hf_models\MiniCPM5-1B')
  )
  foreach ($d in (Get-PSDrive -PSProvider FileSystem -ErrorAction SilentlyContinue)) {
    $cands += (Join-Path $d.Root 'hf_models\MiniCPM5-1B')
  }
  $found = $cands | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
  if ($found) { $dst = $found } else { $dst = $cands[0] }
}
Write-Output ('[fetch] target dir: ' + $dst)
New-Item -ItemType Directory -Force -Path $dst | Out-Null
$base = 'https://hf-mirror.com/openbmb/MiniCPM5-1B/resolve/main'
$files = @('config.json','generation_config.json','tokenizer.json','tokenizer_config.json','special_tokens_map.json','chat_template.jinja','model.safetensors.index.json','model-00000-of-00001.safetensors')
foreach ($f in $files) {
  $out = Join-Path $dst $f
  if ((Test-Path $out) -and ((Get-Item $out).Length -gt 0)) { Write-Output ('SKIP  ' + $f + '  ' + (Get-Item $out).Length); continue }
  Write-Output ('GET   ' + $f)
  & curl.exe -L -C - --retry 5 --retry-delay 3 --connect-timeout 20 --max-time 2400 -o $out ($base + '/' + $f)
  if ($LASTEXITCODE -ne 0) { Write-Output ('FAIL  ' + $f + ' exit=' + $LASTEXITCODE) }
  else { Write-Output ('OK    ' + $f + '  ' + (Get-Item $out).Length + ' bytes') }
}
Write-Output 'DOWNLOAD_DONE'
Get-ChildItem $dst | ForEach-Object { Write-Output ($_.Name + '  ' + $_.Length) }
