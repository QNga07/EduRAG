$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

Write-Host "Đang khởi động chatbot..."
Start-Process -FilePath "python" -ArgumentList "-m", "streamlit", "run", "app.py", "--server.headless", "true", "--server.port", "8501" -WindowStyle Minimized

$ready = $false
for ($i = 0; $i -lt 60; $i++) {
    Start-Sleep -Seconds 2
    try {
        Invoke-WebRequest -Uri "http://localhost:8501" -UseBasicParsing -TimeoutSec 3 | Out-Null
        $ready = $true
        break
    } catch {}
}
if (-not $ready) {
    Write-Host "Chatbot không khởi động được sau 2 phút. Kiểm tra lại thủ công bằng: streamlit run app.py"
    exit 1
}
Write-Host "Chatbot đã sẵn sàng trên máy này (http://localhost:8501)."

Write-Host "Đang tạo đường link công khai..."
$logFile = Join-Path $env:TEMP "cloudflared_tunnel.log"
if (Test-Path $logFile) { Remove-Item $logFile -Force }
Start-Process -FilePath (Join-Path $PSScriptRoot "cloudflared.exe") -ArgumentList "tunnel", "--url", "http://localhost:8501" -RedirectStandardError $logFile -WindowStyle Hidden

$publicUrl = $null
for ($i = 0; $i -lt 30; $i++) {
    Start-Sleep -Seconds 2
    if (Test-Path $logFile) {
        $match = Select-String -Path $logFile -Pattern "https://[a-zA-Z0-9-]+\.trycloudflare\.com" | Select-Object -First 1
        if ($match) {
            $publicUrl = $match.Matches[0].Value
            break
        }
    }
}

if ($publicUrl) {
    Write-Host ""
    Write-Host "==================================================="
    Write-Host " Chatbot đã sẵn sàng! Chia sẻ đường link này:"
    Write-Host " $publicUrl"
    Write-Host "==================================================="
    Write-Host ""
    Write-Host "Lưu ý: đường link này chỉ hoạt động khi máy tính này đang bật và script này còn chạy."
    Write-Host "Đóng cửa sổ Streamlit/cloudflared hoặc tắt máy sẽ làm mất kết nối."
} else {
    Write-Host "Không tìm thấy đường link công khai. Xem chi tiết tại: $logFile"
}
