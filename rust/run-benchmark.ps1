# Rust port benchmarks (Windows)
$ErrorActionPreference = 'Stop'
$rustDir = $PSScriptRoot
$project = (Resolve-Path (Join-Path $rustDir '..')).Path
$python = Join-Path $env:LOCALAPPDATA 'Python\pythoncore-3.14-64\python.exe'
$pythonSource = Join-Path $project 'src\vram_fit.py'
$rustExe = Join-Path $rustDir 'target\release\vram-fit.exe'
$fixture = Join-Path $rustDir 'benchmark.gguf'
$generator = Join-Path $rustDir 'make-benchmark-fixture.py'
& $python $generator
if ($LASTEXITCODE -ne 0) { throw 'GGUF fixture generation failed' }
$common = @($fixture, '--vram-mib', '1920', '--ctx', '7680', '--ctk', 'q8_0', '--ctv', 'q8_0', '--backend', 'auto', '--format', 'json')
$pythonArgs = @($pythonSource) + $common
$rustArgs = $common
$pyResult = (& $python @pythonArgs | Out-String) | ConvertFrom-Json
$rustResult = (& $rustExe @rustArgs | Out-String) | ConvertFrom-Json
$fields = 'model','quantization','layers','embedding','ffn','kv_heads','ctx','ctk','ctv','ngl','backend','vram_mib','estimated_weight_bytes','estimated_fixed_weight_bytes','estimated_layer_bytes','estimated_kv_bytes','reserve_bytes','parameters'
$diffs = @()
foreach ($field in $fields) {
    $pyValue = ConvertTo-Json -InputObject $pyResult.$field -Compress -Depth 10
    $rustValue = ConvertTo-Json -InputObject $rustResult.$field -Compress -Depth 10
    if ($pyValue -cne $rustValue) { $diffs += "$field differs" }
}
if ($diffs.Count) { throw ($diffs -join ', ') }
'JSON parity: 0 differing fields'
foreach ($entry in @(@{Name='Python';Exe=$python;Args=$pythonArgs}, @{Name='Rust';Exe=$rustExe;Args=$rustArgs})) {
    $times = @()
    for ($i = 0; $i -lt 9; $i++) {
        $watch = [Diagnostics.Stopwatch]::StartNew()
        & $entry.Exe @($entry.Args) | Out-Null
        $watch.Stop()
        $times += $watch.Elapsed.TotalMilliseconds
    }
    $sorted = @($times | Sort-Object)
    '{0}: median {1:N2} ms, mean {2:N2} ms (9 runs)' -f $entry.Name, $sorted[4], (($times | Measure-Object -Average).Average)
}
foreach ($entry in @(@{Name='Python';Exe=$python;Args=$pythonArgs}, @{Name='Rust';Exe=$rustExe;Args=$rustArgs})) {
    $argLine = ($entry.Args | ForEach-Object { '"' + $_ + '"' }) -join ' '
    $sampleMax = 0L
    $proc = Start-Process -FilePath $entry.Exe -ArgumentList $argLine -PassThru -WindowStyle Hidden -RedirectStandardOutput (Join-Path $env:TEMP 'vram-rust-bench-out.tmp') -RedirectStandardError (Join-Path $env:TEMP 'vram-rust-bench-err.tmp')
    do {
        $proc.Refresh()
        if ($proc.WorkingSet64 -gt $sampleMax) { $sampleMax = $proc.WorkingSet64 }
        Start-Sleep -Milliseconds 5
    } while (-not $proc.HasExited)
    $proc.WaitForExit()
    if ($sampleMax -eq 0) { throw "$($entry.Name) exited before process sampling" }
    '{0}: PeakWorkingSet64 {1:N1} MiB' -f $entry.Name, ($proc.PeakWorkingSet64 / 1MB)
}



