$ErrorActionPreference = "Stop"

if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    throw "Pythonが見つかりません。Python 3.11または3.12をインストールしてください。"
}

Write-Host "Python: $(& python --version)"

if (-not (Test-Path -LiteralPath ".venv")) {
    & python -m venv .venv
}

$venvPython = Join-Path (Get-Location) ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $venvPython)) {
    throw "仮想環境を作成できませんでした。"
}

& $venvPython -m pip install --upgrade pip
& $venvPython -m pip install -r requirements.txt

Write-Host ""
Write-Host "セットアップが完了しました。"
Write-Host "検索だけを試す例:"
Write-Host '.\.venv\Scripts\python.exe .\rag_pdf_hybrid.py .\documents\portfolio_demo.pdf --question "旅費精算の期限を教えて" --retrieve-only'
Write-Host ""
Write-Host "回答生成にはLM StudioでモデルとLocal Serverを起動してください。"

