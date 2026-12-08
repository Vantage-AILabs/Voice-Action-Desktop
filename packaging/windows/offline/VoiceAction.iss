#define ProductVersion "1.0.4"
[Setup]
#ifdef QwenPack
AppId=VoiceActionDesktop.QwenRuntime
AppName=Voice Action Desktop Qwen Runtime
UsePreviousAppDir=no
DirExistsWarning=no
#else
AppId=VoiceActionDesktop.Offline
AppName=Voice Action Desktop
#endif
AppVersion={#ProductVersion}
#ifdef QwenPack
DefaultDirName={localappdata}\VoiceActionDesktop\QwenPack
#else
DefaultDirName={localappdata}\VoiceActionDesktop\Product
#endif
DisableDirPage=yes
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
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

[Files]
Source: "{#StageDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
#ifdef QwenPack
Name: "{userprograms}\Voice Action Desktop (Qwen Runtime)"; Filename: "{app}\gpu-runtime\pythonw.exe"; Parameters: "-B ""{app}\qwen_launch.py"""; WorkingDir: "{app}"
#else
Name: "{userprograms}\Voice Action Desktop"; Filename: "{app}\runtime\pythonw.exe"; Parameters: "-B -m src.desktop_app.entrypoint"; WorkingDir: "{app}"
Name: "{userdesktop}\Voice Action Desktop"; Filename: "{app}\runtime\pythonw.exe"; Parameters: "-B -m src.desktop_app.entrypoint"; WorkingDir: "{app}"
#endif

#ifdef QwenPack
[Code]
function InitializeSetup(): Boolean;
begin
  Result := FileExists(ExpandConstant('{localappdata}\VoiceActionDesktop\Product\cpu-payload-manifest.json'));
  if not Result then
    MsgBox('Install Voice Action Desktop v1.0.4 first.', mbError, MB_OK);
end;
#else
[Run]
Filename: "{app}\runtime\pythonw.exe"; Parameters: "-B -m src.desktop_app.entrypoint"; WorkingDir: "{app}"; Description: "Open Voice Action Desktop"; Flags: postinstall nowait skipifsilent
#endif
