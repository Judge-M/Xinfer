<#
.SYNOPSIS
    Enables the 'Lock pages in memory' privilege (SeLockMemoryPrivilege) on Windows.
.DESCRIPTION
    Xinfer uses 2 MiB Windows large pages (MEM_LARGE_PAGES) for large HostBuffer
    expert workspaces when SeLockMemoryPrivilege is granted, eliminating 4 KB page
    faults and TLB thrashing under host expert offload.
    The same can be done manually with secpol.msc -> Local Policies -> User Rights Assignment.

    NOTE: Windows applies token privilege changes ONLY after sign-out/sign-in or reboot.
#>

[CmdletBinding()]
param (
    [string]$AccountName = $env:USERNAME
)

function Test-IsAdmin {
    $currentPrincipal = New-Object Security.Principal.WindowsPrincipal(
        [Security.Principal.WindowsIdentity]::GetCurrent())
    return $currentPrincipal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
}

if (-not (Test-IsAdmin)) {
    Write-Host "[!] This script must be run as Administrator." -ForegroundColor Yellow
    Write-Host "    Right-click PowerShell -> 'Run as Administrator', then run:"
    Write-Host "    .\tools\windows\enable_large_pages.ps1"
    Write-Host ""
    Write-Host "    GUI Alternative:"
    Write-Host "    1. Press Win + R, type 'secpol.msc' and press Enter."
    Write-Host "    2. Navigate to: Security Settings -> Local Policies -> User Rights Assignment"
    Write-Host "    3. Double-click 'Lock pages in memory'."
    Write-Host "    4. Click 'Add User or Group...', add '$AccountName', and click OK."
    Write-Host "    5. Sign out of Windows and sign back in."
    exit 1
}

Write-Host "=== Configuring 'Lock pages in memory' (SeLockMemoryPrivilege) for $AccountName ===" -ForegroundColor Cyan

$tempInf = [System.IO.Path]::GetTempFileName()
$tempSdb = [System.IO.Path]::ChangeExtension($tempInf, ".sdb")

try {
    secedit /export /cfg $tempInf | Out-Null

    $content = Get-Content $tempInf -Raw
    $userSid = (New-Object System.Security.Principal.NTAccount($AccountName)).Translate(
        [System.Security.Principal.SecurityIdentifier]).Value

    if ($content -match "SeLockMemoryPrivilege\s*=\s*(.*)") {
        $currentList = $matches[1].Trim()
        if ($currentList -match [regex]::Escape($userSid) -or $currentList -match [regex]::Escape($AccountName)) {
            Write-Host "[OK] $AccountName already possesses SeLockMemoryPrivilege." -ForegroundColor Green
            Write-Host "     If 'whoami /priv' still shows it missing, sign out and sign back in."
            return
        }
        $newList = "$currentList,*$userSid"
        $content = $content -replace "SeLockMemoryPrivilege\s*=.*", "SeLockMemoryPrivilege = $newList"
    } else {
        if ($content -match "\[Privilege Rights\]") {
            $content = $content -replace "\[Privilege Rights\]", "[Privilege Rights]`r`nSeLockMemoryPrivilege = *$userSid"
        } else {
            $content += "`r`n[Privilege Rights]`r`nSeLockMemoryPrivilege = *$userSid`r`n"
        }
    }

    Set-Content -Path $tempInf -Value $content -Encoding ASCII
    secedit /import /db $tempSdb /cfg $tempInf | Out-Null
    secedit /configure /db $tempSdb /cfg $tempInf /areas USER_RIGHTS | Out-Null

    Write-Host "[SUCCESS] SeLockMemoryPrivilege granted to $AccountName ($userSid)." -ForegroundColor Green
    Write-Host "IMPORTANT: Sign out of Windows and sign back in (or restart) for it to take effect." -ForegroundColor Yellow
}
catch {
    Write-Host "[ERROR] Failed to configure privilege automatically: $_" -ForegroundColor Red
}
finally {
    if (Test-Path $tempInf) { Remove-Item $tempInf -Force -ErrorAction SilentlyContinue }
    if (Test-Path $tempSdb) { Remove-Item $tempSdb -Force -ErrorAction SilentlyContinue }
}
