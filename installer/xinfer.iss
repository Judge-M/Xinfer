; Inno Setup 6 installer script for Xinfer (Windows x64)
; Compile with: iscc /DAppVersion=0.1.0 /DStageDir=..\dist\xinfer-win-x64 installer\xinfer.iss

#ifndef AppVersion
  #define AppVersion "0.1.0"
#endif

#ifndef StageDir
  #define StageDir "..\dist\xinfer-win-x64"
#endif

#ifndef OutputDir
  #define OutputDir "..\dist"
#endif

[Setup]
AppId={{8D6B4F6E-3A5B-4B48-9B9C-4E1C5A2C6F10}
AppName=Xinfer
AppVersion={#AppVersion}
AppPublisher=Xinfer Contributors
AppPublisherURL=https://github.com/Judge-M/Xinfer
AppSupportURL=https://github.com/Judge-M/Xinfer/issues
AppUpdatesURL=https://github.com/Judge-M/Xinfer/releases
DefaultDirName={localappdata}\Programs\Xinfer
DefaultGroupName=Xinfer
AllowNoIcons=yes
LicenseFile=..\LICENSE
OutputDir={#OutputDir}
OutputBaseFilename=Xinfer-win-x64-setup
SetupIconFile=..\desktop\src-tauri\icons\icon.ico
Compression=lzma2/normal
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequired=lowest
ChangesEnvironment=yes
UninstallDisplayIcon={app}\xinfer-desktop.exe

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"
Name: "addtopath"; Description: "Add Xinfer CLI tools (xinfer, xinfer-serve, xinfer-swap) to user PATH"; GroupDescription: "System integration:"

[Files]
Source: "{#StageDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\Xinfer"; Filename: "{app}\xinfer-desktop.exe"; WorkingDir: "{app}"
Name: "{group}\Xinfer Model Switcher (xinfer-swap)"; Filename: "{app}\bin\xinfer-swap.exe"; Parameters: "--port 8080"; WorkingDir: "{app}"
Name: "{group}\README"; Filename: "{app}\README.md"
Name: "{group}\{cm:UninstallProgram,Xinfer}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\Xinfer"; Filename: "{app}\xinfer-desktop.exe"; WorkingDir: "{app}"; Tasks: desktopicon

[Registry]
Root: HKCU; Subkey: "Environment"; ValueType: expandsz; ValueName: "Path"; ValueData: "{olddata};{app}\bin"; Tasks: addtopath; Check: NeedsAddPath(ExpandConstant('{app}\bin'))

[Run]
Filename: "{app}\xinfer-desktop.exe"; Description: "Launch Xinfer Desktop"; Flags: nowait postinstall skipifsilent; Check: FileExists(ExpandConstant('{app}\xinfer-desktop.exe'))

[Code]
function NeedsAddPath(Param: string): boolean;
var
  OrigPath: string;
begin
  if not RegQueryStringValue(HKEY_CURRENT_USER, 'Environment', 'Path', OrigPath) then
  begin
    Result := True;
    exit;
  end;
  Result := Pos(';' + Uppercase(Param) + ';', ';' + Uppercase(OrigPath) + ';') = 0;
end;
