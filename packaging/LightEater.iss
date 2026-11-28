; The Windows installer for LightEater (Inno Setup 6).
;
; packaging\build_windows.ps1 compiles this after PyInstaller has made the
; app folder, and passes in what it found:
;
;   ISCC /DAppVersion=0.1.0 /DSourceDir=C:\...\dist\LightEater
;        /DIconFile=C:\...\build\icon\icon.ico /DOutputDir=C:\...\dist
;        packaging\LightEater.iss
;
; It installs for the person running it (no administrator needed), adds a
; Start menu entry and an uninstaller, and can put the `lighteater` command
; on that person's PATH. The PATH gets {app}\bin, which holds only
; lighteater.cmd: {app} itself holds LightEater.exe, and Windows, which
; ignores case and tries .exe before .cmd, would answer `lighteater` with
; the windowed app.

#ifndef AppVersion
  #error AppVersion is not set: build through packaging\build_windows.ps1
#endif

[Setup]
; the AppId stays the same across versions, so an upgrade replaces the old one
AppId={{6F1B7C1E-2B4A-4C8E-9C61-5A2D7E0B4F13}
AppName=LightEater
AppVersion={#AppVersion}
AppPublisher=Cyborg Garden
AppPublisherURL=https://github.com/cyborg-garden/lighteater
AppSupportURL=https://github.com/cyborg-garden/lighteater/issues
DefaultDirName={autopf}\LightEater
DefaultGroupName=LightEater
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir={#OutputDir}
OutputBaseFilename=LightEater-{#AppVersion}-windows-x64-setup
SetupIconFile={#IconFile}
UninstallDisplayIcon={app}\LightEater.exe
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
ChangesEnvironment=yes

[Tasks]
Name: "desktopicon"; Description: "Put LightEater on the desktop"; Flags: unchecked
Name: "addtopath"; Description: "Let me type ""lighteater"" in a terminal"; Flags: unchecked

[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\LightEater"; Filename: "{app}\LightEater.exe"
Name: "{autodesktop}\LightEater"; Filename: "{app}\LightEater.exe"; Tasks: desktopicon

[Registry]
Root: HKCU; Subkey: "Environment"; ValueType: expandsz; ValueName: "Path"; \
  ValueData: "{olddata};{app}\bin"; Tasks: addtopath; Check: NotOnPath(ExpandConstant('{app}\bin'))

[Run]
Filename: "{app}\LightEater.exe"; Description: "Open LightEater"; Flags: nowait postinstall skipifsilent

[Code]
function NotOnPath(Dir: string): Boolean;
var
  Current: string;
begin
  if not RegQueryStringValue(HKEY_CURRENT_USER, 'Environment', 'Path', Current) then
    Current := '';
  Result := Pos(';' + Uppercase(Dir) + ';', ';' + Uppercase(Current) + ';') = 0;
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  Padded, Dir: string;
  P: Integer;
begin
  { take the folder back off the PATH; the person's looks stay in %APPDATA% }
  if CurUninstallStep <> usPostUninstall then
    exit;
  if not RegQueryStringValue(HKEY_CURRENT_USER, 'Environment', 'Path', Padded) then
    exit;
  Dir := ExpandConstant('{app}\bin');
  { padded with ';' at both ends, so only a whole entry matches }
  Padded := ';' + Padded + ';';
  P := Pos(';' + Uppercase(Dir) + ';', Uppercase(Padded));
  if P > 0 then
  begin
    Delete(Padded, P, Length(Dir) + 1);
    RegWriteExpandStringValue(HKEY_CURRENT_USER, 'Environment', 'Path',
      Copy(Padded, 2, Length(Padded) - 2));
  end;
end;
