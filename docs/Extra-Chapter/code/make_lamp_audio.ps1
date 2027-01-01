# Windows PowerShell 5.1. Create new files only. No speaker or microphone access.
param(
    [Parameter(Mandatory=$true)][string]$OutputDir,
    [string]$Voice = "Microsoft Zira Desktop",
    [switch]$WordPairs
)
$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Speech
$cases = Get-Content -LiteralPath (Join-Path $PSScriptRoot "lamp_cases.json") -Raw -Encoding UTF8 | ConvertFrom-Json
if ($WordPairs) {
    $cases = @(
        @{ id = "word-blue"; transcript = "Blue." }
        @{ id = "word-red"; transcript = "Red." }
    )
}
$target = [IO.Directory]::CreateDirectory($ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputDir))
$format = [System.Speech.AudioFormat.SpeechAudioFormatInfo]::new(16000, "Sixteen", "Mono")
$speaker = [System.Speech.Synthesis.SpeechSynthesizer]::new()
try {
    $speaker.SelectVoice($Voice)
    foreach ($item in $cases) {
        $path = Join-Path $target.FullName ($item.id + ".wav")
        $temp = Join-Path $target.FullName ([IO.Path]::GetRandomFileName())
        try {
            $speaker.SetOutputToWaveFile($temp, $format)
            $speaker.Speak($item.transcript)
            $speaker.SetOutputToNull()
            [IO.File]::Move($temp, $path)
        } finally {
            if ([IO.File]::Exists($temp)) { [IO.File]::Delete($temp) }
        }
    }
} finally {
    $speaker.Dispose()
}
