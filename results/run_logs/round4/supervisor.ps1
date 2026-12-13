# Restarts round-4 chains A to E if they stop before finishing (they were interrupted twice, exit 130).
# Each chain skips work already saved, so a restart only repeats the step that was cut off.
$L = "D:\Connor's_Drive\heart-murmur\results\run_logs\round4"
$bash = "C:\Program Files\Git\bin\bash.exe"
while ($true) {
  $left = 0
  foreach ($c in @("chain_a", "chain_b", "chain_c", "chain_d", "chain_e", "rep5_pipeline", "d61_chain")) {
    if (Test-Path "$L\$($c.ToUpper())_DONE") { continue }
    $left++
    $running = Get-CimInstance Win32_Process -Filter "Name='bash.exe'" | Where-Object { $_.CommandLine -like "*$c.sh*" }
    if (-not $running) {
      Add-Content "$L\supervisor.log" "$(Get-Date -Format s) starting $c"
      Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine = "`"$bash`" `"D:/Connor's_Drive/heart-murmur/results/run_logs/round4/$c.sh`""} | Out-Null
    }
  }
  if ($left -eq 0) { Add-Content "$L\supervisor.log" "$(Get-Date -Format s) all done"; break }
  Start-Sleep 180
}
