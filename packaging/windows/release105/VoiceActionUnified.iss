#define ProductVersion "1.0.5"
[Setup]
AppId=VoiceActionDesktop.Release105
AppName=Voice Action Desktop
AppVersion={#ProductVersion}
AppVerName=Voice Action Desktop {#ProductVersion} ({#Edition})
DefaultDirName={localappdata}\VoiceActionDesktop\Release105
UsePreviousAppDir=no
DisableDirPage=yes
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64os
ArchitecturesInstallIn64BitMode=x64os
MinVersion=10.0.19045
AppMutex=Local\VoiceActionDesktop.Release105
SetupLogging=yes
OutputDir={#InstallerOutput}
OutputBaseFilename=Setup
DiskSpanning=yes
DiskSliceSize=1500000000
SlicesPerDisk=1
Compression=lzma2/fast
SolidCompression=no
CloseApplications=yes
RestartApplications=no
UninstallFilesDir={app}\uninstall
UninstallDisplayName=Voice Action Desktop 1.0.5 ({#Edition})
[Files]
Source: "{#VCRedist}"; DestName: "vc_redist.x64.exe"; Flags: dontcopy
Source: "{#CpuStage}\*"; DestDir: "{app}\Product"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#EditionFile}"; DestDir: "{app}"; DestName: "edition.txt"; Flags: ignoreversion
#ifdef FullEdition
Source: "{#QwenStage}\*"; DestDir: "{app}\QwenPack"; Flags: ignoreversion recursesubdirs createallsubdirs
#endif
[Icons]
Name: "{userprograms}\Voice Action Desktop 1.0.5"; Filename: "{app}\Product\runtime\pythonw.exe"; Parameters: "-B ""{app}\Product\release_launcher.py"""; WorkingDir: "{app}\Product"
Name: "{userdesktop}\Voice Action Desktop 1.0.5"; Filename: "{app}\Product\runtime\pythonw.exe"; Parameters: "-B ""{app}\Product\release_launcher.py"""; WorkingDir: "{app}\Product"
[Run]
Filename: "{app}\Product\runtime\pythonw.exe"; Parameters: "-B ""{app}\Product\release_launcher.py"""; WorkingDir: "{app}\Product"; Description: "Open Voice Action Desktop"; Flags: postinstall nowait skipifsilent; Check: HealthPassed
[Code]
var InstallHealthy: Boolean;
function InitializeSetup(): Boolean;
var PreviousEdition: AnsiString;
begin
  Result := True;
  if LoadStringFromFile(ExpandConstant('{localappdata}\VoiceActionDesktop\Release105\edition.txt'), PreviousEdition) then
    if PreviousEdition <> '{#Edition}' then begin
      MsgBox('Uninstall the other Voice Action Desktop 1.0.5 edition before changing editions. Your settings are retained.', mbInformation, MB_OK);
      Result := False;
    end;
end;

function VCRuntimeReady(): Boolean;
var Installed, Major, Minor, Bld, Rbld: Cardinal;
    Key: String;
begin
  Key := 'SOFTWARE\Microsoft\VisualStudio\14.0\VC\Runtimes\x64';
  Result := False;
  if not RegQueryDWordValue(HKLM64, Key, 'Installed', Installed) then Exit;
  if Installed <> 1 then Exit;
  if not RegQueryDWordValue(HKLM64, Key, 'Major', Major) then Exit;
  if not RegQueryDWordValue(HKLM64, Key, 'Minor', Minor) then Exit;
  if not RegQueryDWordValue(HKLM64, Key, 'Bld', Bld) then Exit;
  if not RegQueryDWordValue(HKLM64, Key, 'Rbld', Rbld) then Exit;
  if Major <> {#VCMajor} then begin
    Result := Major > {#VCMajor};
    Exit;
  end;
  if Minor <> {#VCMinor} then begin
    Result := Minor > {#VCMinor};
    Exit;
  end;
  if Bld <> {#VCBuild} then begin
    Result := Bld > {#VCBuild};
    Exit;
  end;
  Result := Rbld >= {#VCRevision};
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
var Code: Integer;
begin
  Result := '';
  if VCRuntimeReady() then Exit;
  WizardForm.StatusLabel.Caption := 'Installing Microsoft Visual C++ runtime...';
  ExtractTemporaryFile('vc_redist.x64.exe');
  if not ShellExec('runas', ExpandConstant('{tmp}\vc_redist.x64.exe'),
    '/install /quiet /norestart', '', SW_HIDE, ewWaitUntilTerminated, Code) then begin
    Result := 'Microsoft runtime installation could not start. Administrator approval is required.';
    Exit;
  end;
  if (Code = 3010) or (Code = 1641) then begin
    NeedsRestart := True;
    Result := 'Microsoft runtime requires a restart. Restart Windows and run Setup again.';
    Exit;
  end;
  if ((Code <> 0) and (Code <> 1638)) or not VCRuntimeReady() then
    Result := 'Microsoft runtime installation or version verification failed. Code: ' + IntToStr(Code);
end;

function HealthPassed(): Boolean;
begin
  Result := InstallHealthy;
end;

procedure CurStepChanged(CurStep: TSetupStep);
var Code: Integer;
begin
  if CurStep = ssPostInstall then begin
    InstallHealthy := False;
    WizardForm.StatusLabel.Caption := 'Checking installed CPU runtime and model files...';
    if Exec(ExpandConstant('{app}\Product\runtime\python.exe'),
      '-B "' + ExpandConstant('{app}\Product\release_health.py') + '"',
      ExpandConstant('{app}\Product'), SW_HIDE, ewWaitUntilTerminated, Code) then
      InstallHealthy := Code = 0;
    if not InstallHealthy then begin
      Log('Installed runtime health check failed. Automatic launch disabled.');
      SuppressibleMsgBox('Installation health check failed. Do not use this installation until repaired. See Release105State\installation-health.json and the Setup log.', mbError, MB_OK, IDOK);
    end;
  end;
end;

function GetCustomSetupExitCode(): Integer;
begin
  if InstallHealthy then Result := 0 else Result := 100;
end;
