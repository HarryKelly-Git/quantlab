# Run the crypto trend PAPER bot every day at 1:10 pm on this PC's clock (New Zealand time), which is after 00:00 UTC
# all year. If the PC was asleep or off, it runs when the PC is next on.
# Turn on:  powershell -ExecutionPolicy Bypass -File scripts\crypto_bot_schedule.ps1
# Turn off: Unregister-ScheduledTask -TaskName "QuantLab crypto bot"
$cmd = Join-Path $PSScriptRoot "crypto_bot_daily.cmd"
$action = New-ScheduledTaskAction -Execute "cmd.exe" -Argument "/c `"`"$cmd`" quiet`"" -WorkingDirectory (Split-Path $PSScriptRoot)
$trigger = New-ScheduledTaskTrigger -Daily -At "13:10"
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit (New-TimeSpan -Minutes 10)
Register-ScheduledTask -TaskName "QuantLab crypto bot" -Action $action -Trigger $trigger -Settings $settings -Description "Paper trading only" -Force
