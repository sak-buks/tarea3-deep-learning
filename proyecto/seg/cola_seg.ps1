# Cola única de segmentación (Tarea 3). Corre sin intervención, en orden de prioridad.
#
#   powershell -ExecutionPolicy Bypass -File cola_seg.ps1
#
# - Las tareas están en cola_tareas.txt (una por línea: id | entorno | argumentos). Se relee antes de cada tarea,
#   así que se pueden agregar tareas mientras la cola corre.
# - Cada tarea escribe su log en logs\<id>.log y deja cola_estado\<id>.ok o .fail.
# - Si una tarea falla se reintenta una vez (los scripts reanudan lo ya hecho); si vuelve a fallar se marca .fail
#   y la cola sigue con la siguiente. Para repetir una tarea, borra su .ok / .fail.
# - Si no quedan tareas pendientes y no existe cola_estado\CERRADA, espera 60 s y vuelve a mirar.
# - Mantiene el PC despierto mientras corre.

$ErrorActionPreference = "Continue"
$AQUI = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $AQUI
$ENVS = @{ "t3_seg" = "C:\Users\ivanj\miniconda3\envs\t3_seg\python.exe"; "mmdet" = "C:\Users\ivanj\miniconda3\envs\wdsd_mmdet\python.exe" }
$EST = Join-Path $AQUI "cola_estado"; $LOGS = Join-Path $AQUI "logs"
New-Item -ItemType Directory -Force $EST, $LOGS | Out-Null
$env:KERAS_BACKEND = "torch"; $env:PYTHONIOENCODING = "utf-8"; $env:PYTHONUNBUFFERED = "1"

Add-Type -Namespace W -Name P -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
[W.P]::SetThreadExecutionState(0x80000001) | Out-Null   # ES_CONTINUOUS | ES_SYSTEM_REQUIRED

function Write-Cola($msg) { $l = "[{0}] {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $msg; Write-Host $l; Add-Content -Path (Join-Path $LOGS "cola.log") -Value $l -Encoding utf8 }

Write-Cola "=== Cola iniciada"
while ($true) {
    $next = $null
    foreach ($line in Get-Content (Join-Path $AQUI "cola_tareas.txt") -Encoding utf8) {
        $line = ($line -split "#")[0].Trim()          # comentarios al final de la línea
        if (-not $line) { continue }
        $p = $line.Split("|") | ForEach-Object { $_.Trim() }
        if ((Test-Path "$EST\$($p[0]).ok") -or (Test-Path "$EST\$($p[0]).fail")) { continue }
        $next = $p; break
    }
    if (-not $next) {
        if (Test-Path "$EST\CERRADA") { break }
        Start-Sleep -Seconds 60; continue
    }
    $id, $envname, $cmd = $next[0], $next[1], $next[2]
    $ok = $false
    foreach ($intento in 1, 2) {
        Write-Cola "INICIO $id (intento $intento): $envname $cmd"
        $t0 = Get-Date
        $argv = @($cmd -split "\s+" | Where-Object { $_ })
        & $ENVS[$envname] @argv 2>&1 | ForEach-Object { "$_" } | Add-Content -Path (Join-Path $LOGS "$id.log") -Encoding utf8
        $code = $LASTEXITCODE
        $min = [math]::Round(((Get-Date) - $t0).TotalMinutes, 1)
        if ($code -eq 0) { $ok = $true; Write-Cola "OK $id ($min min)"; break }
        Write-Cola "FALLO $id código $code ($min min)"
    }
    if ($ok) { Set-Content "$EST\$id.ok" (Get-Date) } else { Set-Content "$EST\$id.fail" (Get-Date) }
}
Write-Cola "=== Cola terminada"
[W.P]::SetThreadExecutionState(0x80000000) | Out-Null
