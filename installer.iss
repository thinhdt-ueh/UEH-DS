; Inno Setup script for UEH-DS — packages the PyInstaller onedir build
; (dist\UEH-DS\) into a single installer .exe for offline distribution.
;
; Build order:
;   1. .venv\Scripts\pyinstaller.exe app.spec --noconfirm   (produces dist\UEH-DS\)
;   2. ISCC.exe installer.iss                               (produces installer_output\UEH-DS-Setup.exe)

#define MyAppName "UEH-DS"
#define MyAppVersion "1.0.0"
#define MyAppPublisher "University of Economics Ho Chi Minh City (UEH)"
#define MyAppExeName "UEH-DS.exe"
#define MyAppLauncher "Launch-UEH-DS.bat"

[Setup]
AppId={{B6E6C6C1-6E62-4C1B-9C7E-UEHDS00001}}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
DefaultDirName={autopf}\{#MyAppName}
DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes
OutputDir=installer_output
OutputBaseFilename=UEH-DS-Setup
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Create a &desktop shortcut"; GroupDescription: "Additional icons:"

[Files]
Source: "dist\UEH-DS\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "redist\vc_redist.x64.exe"; DestDir: "{tmp}"; Flags: deleteafterinstall

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppLauncher}"; IconFilename: "{app}\{#MyAppExeName}"; WorkingDir: "{app}"
Name: "{group}\Uninstall {#MyAppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppLauncher}"; IconFilename: "{app}\{#MyAppExeName}"; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppLauncher}"; Description: "Launch {#MyAppName} now"; WorkingDir: "{app}"; Flags: nowait postinstall skipifsilent

[Code]
// NumPy's precompiled wheels need the Microsoft Visual C++ Runtime present
// system-wide — PyInstaller bundles most of it, but not all of it, so on a
// machine that never had this installed, NumPy fails with a cryptic
// "DLL load failed" error. Silently install it (needs its own elevation
// since the main app install can run without admin rights).
procedure InstallVCRedist;
var
  ResultCode: Integer;
begin
  if not ShellExec('runas', ExpandConstant('{tmp}\vc_redist.x64.exe'), '/install /quiet /norestart', '', SW_SHOWNORMAL, ewWaitUntilTerminated, ResultCode) then
  begin
    MsgBox('Could not install the Visual C++ Redistributable automatically (needed by UEH-DS). If the app fails to start with a "DLL load failed" error, please download and install it manually from https://aka.ms/vs/17/release/vc_redist.x64.exe', mbInformation, MB_OK);
  end;
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if CurStep = ssPostInstall then
    InstallVCRedist;
end;
