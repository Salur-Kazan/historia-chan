; Lightweight Windows web-installer for Historia-chan (Inno Setup 6.1+).
; Downloads Historia-chan-<AppVersion>-windows-x64.zip from GitHub Releases,
; extracts it to the install directory, and creates Start Menu / Desktop icons.
;
; Build on Windows:
;   ISCC.exe /DAppVersion=0.1.0 packaging\historia_websetup.iss

#ifndef AppVersion
  #define AppVersion "0.1.0"
#endif

#define AppName "Historia-chan"
#define AppPublisher "Salur-Kazan"
#define AppURL "https://github.com/Salur-Kazan/historia-chan"
#define AppExeName "Historia-chan.exe"
#define ZipName "Historia-chan-" + AppVersion + "-windows-x64.zip"
#define DownloadURL AppURL + "/releases/download/v" + AppVersion + "/" + ZipName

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
OutputBaseFilename=Historia-chan-{#AppVersion}-WebSetup
SetupIconFile=..\assets\historia_h_icon.ico
UninstallDisplayIcon={app}\{#AppExeName}
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Icons]
Name: "{autoprograms}\{#AppName}"; Filename: "{app}\{#AppExeName}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExeName}"; Tasks: desktopicon

[UninstallDelete]
Type: filesandordirs; Name: "{app}"

[Run]
Filename: "{app}\{#AppExeName}"; Description: "{cm:LaunchProgram,{#StringChange(AppName, '&', '&&')}}"; Flags: nowait postinstall skipifsilent

[Code]
var
  DownloadPage: TDownloadWizardPage;

procedure InitializeWizard;
begin
  DownloadPage := CreateDownloadPage(
    'Downloading {#AppName}',
    'Fetching {#ZipName} from GitHub Releases...',
    nil
  );
end;

function NextButtonClick(CurPageID: Integer): Boolean;
begin
  if CurPageID = wpReady then begin
    DownloadPage.Clear;
    DownloadPage.Add('{#DownloadURL}', '{#ZipName}', '');
    DownloadPage.Show;
    try
      try
        DownloadPage.Download;
        Result := True;
      except
        if DownloadPage.AbortedByUser then
          Log('Download aborted by user.')
        else
          SuppressibleMsgBox(AddPeriod(GetExceptionMessage), mbCriticalError, MB_OK, IDOK);
        Result := False;
      end;
    finally
      DownloadPage.Hide;
    end;
  end else
    Result := True;
end;

procedure CurStepChanged(CurStep: TSetupStep);
var
  ResultCode: Integer;
  ZipPath, Params: String;
begin
  if CurStep = ssInstall then begin
    ZipPath := ExpandConstant('{tmp}\{#ZipName}');
    ForceDirectories(ExpandConstant('{app}'));
    Params := '-NoProfile -ExecutionPolicy Bypass -Command "Expand-Archive -LiteralPath ''' +
              ZipPath + ''' -DestinationPath ''' + ExpandConstant('{app}') + ''' -Force"';
    if not Exec('powershell.exe', Params, '', SW_HIDE, ewWaitUntilTerminated, ResultCode) or (ResultCode <> 0) then begin
      MsgBox('Failed to extract {#ZipName} (exit code ' + IntToStr(ResultCode) + ').', mbError, MB_OK);
    end;
  end;
end;
