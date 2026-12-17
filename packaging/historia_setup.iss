; Standard offline Windows installer for Historia-chan (Inno Setup 6).
; Bundles dist\Historia-chan\ into a single per-user Setup.exe (no admin needed).
;
; Build on Windows:
;   ISCC.exe /DAppVersion=0.1.0 packaging\historia_setup.iss

#ifndef AppVersion
  #define AppVersion "0.1.0"
#endif

#define AppName "Historia-chan"
#define AppPublisher "Salur-Kazan"
#define AppURL "https://github.com/Salur-Kazan/historia-chan"
#define AppExeName "Historia-chan.exe"

[Setup]
AppId={{B8E4C7A2-6D1F-4F3C-9A2E-51C8D3E9F401}
AppName={#AppName}
AppVersion={#AppVersion}
AppPublisher={#AppPublisher}
AppPublisherURL={#AppURL}
AppSupportURL={#AppURL}/issues
AppUpdatesURL={#AppURL}/releases
DefaultDirName={autopf}\{#AppName}
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
OutputDir=out
OutputBaseFilename=Historia-chan-{#AppVersion}-Setup
SetupIconFile=..\assets\historia_h_icon.ico
UninstallDisplayIcon={app}\{#AppExeName}
Compression=lzma2/fast
SolidCompression=no
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
Source: "..\dist\Historia-chan\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\{#AppName}"; Filename: "{app}\{#AppExeName}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExeName}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#AppExeName}"; Description: "{cm:LaunchProgram,{#StringChange(AppName, '&', '&&')}}"; Flags: nowait postinstall skipifsilent
