; Inno Setup script: ISCC /DAppVersion=0.1.0 /DStage=C:\stage /DOut=C:\out installer.iss
#ifndef AppVersion
  #error AppVersion missing
#endif
[Setup]
AppId={{6B0E5B0C-2C5B-4E0B-9C43-7D5C3E9E6E51}
AppName=Crest Studio
AppVersion={#AppVersion}
AppPublisher=Crest Physics
DefaultDirName={localappdata}\Programs\Crest Studio
DefaultGroupName=Crest Studio
DisableProgramGroupPage=yes
; for one user, without administrator rights; the application folder is writable for the components below
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0.18362
OutputDir={#Out}
OutputBaseFilename=CrestStudio-{#AppVersion}-windows-x64
SetupIconFile={#Stage}\crest.ico
UninstallDisplayIcon={app}\crest.ico
Compression=lzma2/normal
SolidCompression=yes
LZMANumBlockThreads=4
WizardStyle=modern
CloseApplications=yes

[Languages]
Name: "tr"; MessagesFile: "compiler:Languages\Turkish.isl"
Name: "en"; MessagesFile: "compiler:Default.isl"

[CustomMessages]
tr.Gmsh=Geometri bileşenini indir (Gmsh 4.15.2, GPL lisanslı; internet gerekir)
en.Gmsh=Download the geometry component (Gmsh 4.15.2, GPL licence; needs the internet)
tr.Cuda=NVIDIA GPU desteğini indir (yaklaşık 3 GB; internet gerekir)
en.Cuda=Download NVIDIA GPU support (about 3 GB; needs the internet)
tr.Loading=Bileşenler indiriliyor…
en.Loading=Downloading components…
tr.Parts=Bileşenler
en.Parts=Components

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"
Name: "gmsh"; Description: "{cm:Gmsh}"; GroupDescription: "{cm:Parts}"
Name: "cuda"; Description: "{cm:Cuda}"; GroupDescription: "{cm:Parts}"; Flags: unchecked

[Files]
Source: "{#Stage}\*"; DestDir: "{app}"; Flags: recursesubdirs createallsubdirs ignoreversion

[Icons]
Name: "{group}\Crest Studio"; Filename: "{app}\runtime\pythonw.exe"; Parameters: "-m crest_desktop"; WorkingDir: "{app}\desktop"; IconFilename: "{app}\crest.ico"
Name: "{autodesktop}\Crest Studio"; Filename: "{app}\runtime\pythonw.exe"; Parameters: "-m crest_desktop"; WorkingDir: "{app}\desktop"; IconFilename: "{app}\crest.ico"; Tasks: desktopicon

[Run]
Filename: "{app}\runtime\python.exe"; Parameters: "-m crest_desktop.components gmsh"; WorkingDir: "{app}\desktop"; StatusMsg: "{cm:Loading}"; Tasks: gmsh; Flags: runhidden
Filename: "{app}\runtime\python.exe"; Parameters: "-m crest_desktop.components cuda"; WorkingDir: "{app}\desktop"; StatusMsg: "{cm:Loading}"; Tasks: cuda
Filename: "{app}\runtime\pythonw.exe"; Parameters: "-m crest_desktop"; WorkingDir: "{app}\desktop"; Description: "{cm:LaunchProgram,Crest Studio}"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
; packages and byte code added after the installation; the data of the user is elsewhere and stays
Type: filesandordirs; Name: "{app}"
