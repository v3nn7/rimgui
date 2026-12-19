# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
#
# Antigravity Stop hook handler for Cairn Engine project-local /afk mode.
# Reads the Stop hook JSON payload from stdin and emits a strict JSON decision.

$ErrorActionPreference = 'Stop'

function Emit-Decision {
    param(
        [string]$Decision,
        [string]$Reason = ''
    )

    if ([string]::IsNullOrEmpty($Reason)) {
        $payload = @{ decision = $Decision }
    } else {
        $payload = @{ decision = $Decision; reason = $Reason }
    }

    [Console]::Out.Write(($payload | ConvertTo-Json -Compress))
    exit 0
}

try {
    $rawInput = [Console]::In.ReadToEnd()
    if ([string]::IsNullOrWhiteSpace($rawInput)) {
        Emit-Decision -Decision 'stop'
    }

    $inputData = $rawInput | ConvertFrom-Json
    $agentsRoot = Split-Path -Parent $PSScriptRoot
    $stateFile = Join-Path $agentsRoot 'afk.enabled'

    $terminationReason = ''
    if ($null -ne $inputData.PSObject.Properties['terminationReason']) {
        $terminationReason = [string]$inputData.terminationReason
    }

    if ($terminationReason -ne 'NO_TOOL_CALL') {
        Emit-Decision -Decision 'stop'
    }

    $lastUserInput = ''
    if ($null -ne $inputData.PSObject.Properties['lastUserInput']) {
        $lastUserInput = ([string]$inputData.lastUserInput).Trim()
    }

    if ($lastUserInput -match '^/afk\s+(stop|off)\b') {
        if (Test-Path -LiteralPath $stateFile) {
            Remove-Item -LiteralPath $stateFile -Force -ErrorAction SilentlyContinue
        }
        Emit-Decision -Decision 'stop'
    }

    if ($lastUserInput -match '^/afk\b') {
        if (-not (Test-Path -LiteralPath $stateFile)) {
            [System.IO.File]::WriteAllText($stateFile, "enabled`n")
        }
        Emit-Decision -Decision 'continue' -Reason 'AFK autonomous mode is active. Follow .agents/skills/afk/SKILL.md: orient via AFK_LOG.md, pick the next high-value slice, build and verify it, log the iteration, and continue until /afk stop.'
    }

    if (Test-Path -LiteralPath $stateFile) {
        Emit-Decision -Decision 'continue' -Reason 'AFK autonomous mode is active. Continue with the next iteration in AFK_LOG.md until /afk stop.'
    }

    Emit-Decision -Decision 'stop'
} catch {
    # Fail open on any unexpected parsing or I/O error.
    Emit-Decision -Decision 'stop'
}
