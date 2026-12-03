$ErrorActionPreference = "Stop"

$MaxFileBytes = 10 * 1024 * 1024
$MaxDiffBytes = 100 * 1024 * 1024
$ForbiddenPattern = '\.(safetensors|bin|pt|pth|ckpt|gguf|onnx|h5|pkl)$|^\.env$|^\.env\.|optimizer|scheduler|rng_state|global_step|checkpoint-'

$Files = Get-ChildItem -Recurse -File | Where-Object {
    $_.FullName -notmatch '\\\.venv\\' -and
    $_.FullName -notmatch '\\\.git\\' -and
    $_.FullName -notmatch '\\runs\\' -and
    $_.FullName -notmatch '\\data\\raw\\' -and
    $_.FullName -notmatch '\\data\\cache\\' -and
    $_.FullName -notmatch '\\data\\processed\\' -and
    $_.FullName -notmatch '\\data\\evals\\' -and
    $_.FullName -notmatch '\\export_clean\\'
}

$TotalBytes = 0
foreach ($f in $Files) {
    $rel = $f.FullName.Substring((Get-Location).Path.Length + 1)
    if ($rel -ne ".env.example" -and $rel -match $ForbiddenPattern) {
        if ($rel -eq ".env") {
            Write-Host "OK (gitignored local secret file present): $rel"
            continue
        }
        Write-Error "FAIL: Forbidden file detected in workspace: $rel"
    }
    if ($f.Length -gt $MaxFileBytes) {
        Write-Error "FAIL: $rel exceeds 10 MB limit ($($f.Length) bytes)"
    }
    $TotalBytes += $f.Length
}

Write-Host ("Total tracked-candidate footprint: {0:N2} MB / 100 MB limit" -f ($TotalBytes / 1MB))
if ($TotalBytes -gt $MaxDiffBytes) {
    Write-Error "FAIL: Total footprint exceeds 100 MB Halo limit!"
}
Write-Host "PASS: Workspace size and zero-weights hygiene verified."
