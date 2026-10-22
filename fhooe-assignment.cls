%% ============================================================================
%%  fhooe-assignment.cls
%%  Assignment template in the colours of FH Oberösterreich
%%
%%  Features
%%   - one-line running header (course | assignment no.), not on the first page
%%   - page number in a red box, alternating between right and left corner
%%   - large info box at the top of page 1 (no separate title page)
%%   - "definition" box (like in presentations)
%%   - sans serif for header/footer/headings, serif for body text (black)
%%
%%  Options:  english (default) | ngerman | german    10pt | 11pt (default) | 12pt
%% ============================================================================
\NeedsTeXFormat{LaTeX2e}
\ProvidesClass{fhooe-assignment}[2026/09/28 v1.1 FH OOe assignment template]

\RequirePackage{xkeyval}
\RequirePackage{etoolbox}

% ----------------------------------------------------------------------------
%  Options and language-dependent labels
% ----------------------------------------------------------------------------
\def\fh@fs{11pt}
\def\fh@lang{english}
\def\fh@label{Assignment}
\def\fh@lbl@course{Course}
\def\fh@lbl@name{Student}
\def\fh@lbl@date{Date}

\DeclareOption{10pt}{\def\fh@fs{10pt}}
\DeclareOption{11pt}{\def\fh@fs{11pt}}
\DeclareOption{12pt}{\def\fh@fs{12pt}}
\DeclareOption{english}{\def\fh@lang{english}}
\newcommand{\fh@german}{%
  \def\fh@lang{ngerman}%
  \def\fh@label{Übung}%
  \def\fh@lbl@course{Lehrveranstaltung}%
  \def\fh@lbl@name{Name}%
  \def\fh@lbl@date{Datum}%
}
\DeclareOption{ngerman}{\fh@german}
\DeclareOption{german}{\fh@german}
\DeclareOption*{\PassOptionsToClass{\CurrentOption}{article}}
\ProcessOptions\relax

\LoadClass[a4paper,\fh@fs,twoside]{article}

% ----------------------------------------------------------------------------
%  Fonts: serif body (Latin Modern), sans serif headings (Helvetica clone)
% ----------------------------------------------------------------------------
\RequirePackage[T1]{fontenc}
\RequirePackage{lmodern}
\RequirePackage[scaled=.92]{helvet}     % sets the default sans serif font
\RequirePackage[\fh@lang]{babel}
\RequirePackage{microtype}

% ----------------------------------------------------------------------------
%  Common packages
% ----------------------------------------------------------------------------
\RequirePackage{amsmath,amssymb}
\RequirePackage{graphicx}
\RequirePackage{booktabs}
\RequirePackage{array,tabularx}
\RequirePackage{xcolor}
\RequirePackage{listings}
\RequirePackage[skins,breakable,listings]{tcolorbox}
\RequirePackage{fancyhdr}
\RequirePackage[nobottomtitles*]{titlesec}   % no headings alone at page bottom
\RequirePackage{caption}
\RequirePackage{float}

% ----------------------------------------------------------------------------
%  Colours  (source: FH OÖ brand colours - adjust here if needed)
% ----------------------------------------------------------------------------
\definecolor{fhred}{HTML}{E40726}       % FH OÖ red
\definecolor{fhdark}{HTML}{192221}      % FH OÖ dark anthracite

% ----------------------------------------------------------------------------
%  Page geometry and text layout
% ----------------------------------------------------------------------------
\RequirePackage[a4paper,inner=2cm,outer=2cm,top=2.3cm,bottom=2.3cm,%
                headheight=15pt,headsep=0.8cm,footskip=1.2cm]{geometry}
\setlength{\parindent}{0pt}
\setlength{\parskip}{0.6em plus 0.2em minus 0.1em}
\linespread{1.08}

% ----------------------------------------------------------------------------
%  Metadata (set with \fhsetup{key=value, ...})
% ----------------------------------------------------------------------------
\def\fh@abbr{}\def\fh@number{}\def\fh@course{}\def\fh@title{}%
\def\fh@name{}\def\fh@date{}

\define@key{fh}{abbr}{\def\fh@abbr{#1}}
\define@key{fh}{number}{\def\fh@number{#1}}
\define@key{fh}{label}{\def\fh@label{#1}}
\define@key{fh}{course}{\def\fh@course{#1}}
\define@key{fh}{title}{\def\fh@title{#1}}
\define@key{fh}{name}{\def\fh@name{#1}}
\define@key{fh}{date}{\def\fh@date{#1}}
\newcommand{\fhsetup}[1]{\setkeys{fh}{#1}}

% ----------------------------------------------------------------------------
%  Header / footer
% ----------------------------------------------------------------------------
\newcommand{\fh@headertext}{%
  \textbf{\fh@abbr}%
  \ifdefempty{\fh@number}{}{\ \textcolor{fhred}{\textbar}\ \fh@label\ \fh@number}%
}
\newcommand{\fh@pagebox}{%
  {\setlength{\fboxsep}{4pt}%
   \colorbox{fhred}{\makebox[2em][c]{\color{white}\sffamily\bfseries\small\strut\thepage}}}%
}

\pagestyle{fancy}
\fancyhf{}
\fancyhead[L]{\sffamily\small\color{fhdark}\fh@headertext}
\fancyfoot[RO,LE]{\fh@pagebox}          % odd pages: right corner, even: left
\renewcommand{\headrulewidth}{0.6pt}
\renewcommand{\footrulewidth}{0pt}
\renewcommand{\headrule}{{\color{fhred}\hrule\@height\headrulewidth\@width\headwidth}}

% first page (and every "plain" page): no header, only the page-number box
\fancypagestyle{plain}{%
  \fancyhf{}%
  \renewcommand{\headrulewidth}{0pt}%
  \fancyfoot[RO,LE]{\fh@pagebox}%
}

% ----------------------------------------------------------------------------
%  Section titles (sans serif, coloured)
% ----------------------------------------------------------------------------
\titleformat{\section}
  {\sffamily\bfseries\Large\color{fhred}}{\thesection}{0.7em}{}
  [{\color{fhred}\titlerule[0.8pt]}]
\titleformat{\subsection}
  {\sffamily\bfseries\large\color{fhred}}{\thesubsection}{0.7em}{}
\titleformat{\subsubsection}
  {\sffamily\bfseries\normalsize\color{fhdark}}{\thesubsubsection}{0.7em}{}
\titlespacing*{\section}{0pt}{2.4ex plus 1ex minus .2ex}{1.2ex plus .2ex}
\titlespacing*{\subsection}{0pt}{2.0ex plus 1ex minus .2ex}{0.8ex plus .2ex}
\titlespacing*{\subsubsection}{0pt}{1.6ex plus .8ex minus .2ex}{0.6ex plus .2ex}

% ----------------------------------------------------------------------------
%  Definition box:  \begin{definition}[optional title] ... \end{definition}
% ----------------------------------------------------------------------------
\newtcolorbox[auto counter]{definition}[1][]{%
  enhanced, breakable,
  arc=1.5pt, boxrule=0.6pt,
  colback=fhred!5!white, colframe=fhred, coltitle=white,
  fonttitle=\sffamily\bfseries\small,
  left=8pt, right=8pt, top=6pt, bottom=6pt, toptitle=3pt, bottomtitle=3pt,
  before skip=1em, after skip=1em,
  title={\ifstrempty{#1}{Definition~\thetcbcounter}{Definition~\thetcbcounter:\ #1}},
}

% ----------------------------------------------------------------------------
%  AI disclaimer section:  \begin{aidisclaimer}[optional title] ... \end{aidisclaimer}
% ----------------------------------------------------------------------------
\newtcolorbox[auto counter]{aidisclaimer}[1][]{%
  enhanced, breakable,
  arc=1.5pt, boxrule=0.6pt,
  colback=fhred!5!white, colframe=fhred, coltitle=white,
  fonttitle=\sffamily\bfseries\small,
  left=8pt, right=8pt, top=6pt, bottom=6pt, toptitle=3pt, bottomtitle=3pt,
  before skip=1em, after skip=1em,
  title={\ifstrempty{#1}{AI use disclaimer}{#1}},
}

% ----------------------------------------------------------------------------
%  Code box:  \begin{codeblock}[Optional caption]{Language} ... \end{codeblock}
%  e.g.  \begin{codeblock}[Bubble sort]{Python}  ...  \end{codeblock}
%  "Language" is passed straight to listings (Python, Java, C++, [x86masm]Assembler,
%  bash, ..., or {} / {text} for no highlighting at all).
% ----------------------------------------------------------------------------
% Python triple-quoted docstrings are recognised as comments, not strings.
% (This must be set via \lstset at the top level -- putting a "..." delimiter
%  directly inside tcolorbox's "listing options={...}" breaks catcodes.)
\lstset{
  morecomment=[s]{"""}{"""},
  morecomment=[s]{'''}{'''},
}

\newtcblisting[auto counter]{codeblock}[2][]{%
  enhanced, breakable, listing only,
  arc=1.5pt, boxrule=0.6pt,
  colback=fhdark!3!white, colframe=fhdark, coltitle=white,
  fonttitle=\sffamily\bfseries\small,
  left=6pt, right=6pt, top=4pt, bottom=2pt, toptitle=0pt, bottomtitle=0pt,
  before skip=1em, after skip=1em,
  listing options={
    language=#2,
    basicstyle=\ttfamily\small,
    keywordstyle=\color{fhred}\bfseries,
    commentstyle=\itshape\color{black!55},
    stringstyle=\color{fhdark},
    identifierstyle=\color{black},
    showstringspaces=false,
    breaklines=true,
    breakatwhitespace=false,
    tabsize=2,
    columns=fullflexible,
    keepspaces=true,
    frame=none,
  },
  title={Code~\thetcbcounter\ifstrempty{#1}{}{:\ #1}\ifstrempty{#2}{}{\ (#2)}},
}

% ----------------------------------------------------------------------------
%  Code box with line numbering: 
% \begin{codeblock}[Optional caption]{Language} ... \end{codeblock}
%  e.g.  \begin{codeblock}[Bubble sort]{Python}  ...  \end{codeblock}
%  "Language" is passed straight to listings (Python, Java, C++, [x86masm]Assembler,
%  bash, ..., or {} / {text} for no highlighting at all).
% ----------------------------------------------------------------------------
\newtcblisting[auto counter]{codeblock-linenr}[2][]{%
  enhanced, breakable, listing only,
  arc=1.5pt, boxrule=0.6pt,
  colback=fhdark!3!white, colframe=fhdark, coltitle=white,
  fonttitle=\sffamily\bfseries\small,
  left=14pt, right=6pt, top=4pt, bottom=2pt, toptitle=0pt, bottomtitle=0pt,
  before skip=1em, after skip=1em,
  listing options={
    language=#2,
    basicstyle=\ttfamily\small,
    keywordstyle=\color{fhred}\bfseries,
    commentstyle=\itshape\color{black!55},
    stringstyle=\color{fhdark},
    identifierstyle=\color{black},
    showstringspaces=false,
    breaklines=true,
    breakatwhitespace=false,
    tabsize=2,
    columns=fullflexible,
    keepspaces=true,
    frame=none,
    xleftmargin=0pt,
    numbers=left,
    numberstyle=\tiny\color{black!50},
    stepnumber=1,
    numbersep=8pt,
  },
  title={Code~\thetcbcounter\ifstrempty{#1}{}{:\ #1}\ifstrempty{#2}{}{\ (#2)}},
}

% ----------------------------------------------------------------------------
%  Info box at the top of the first page:  \makeassignmenthead
% ----------------------------------------------------------------------------
\newcommand{\fh@row}[2]{\ifdefempty{#2}{}{#1 & #2 \\}}

\newcommand{\makeassignmenthead}{%
  \thispagestyle{plain}%
  \begin{tcolorbox}[enhanced, colback=white, colframe=fhred, coltitle=white,
      fonttitle=\sffamily\bfseries\large, arc=2pt, boxrule=1pt,
      left=10pt, right=10pt, top=8pt, bottom=8pt, toptitle=4pt, bottomtitle=4pt,
      title={\textbf{\fh@abbr}\ifdefempty{\fh@number}{}{\ \textbar\ \fh@label\ \fh@number}}]
    {\raggedright\sffamily\bfseries\huge\color{fhdark}\fh@title\par}
    \vspace{6pt}
    {\color{fhred}\hrule height 0.8pt}
    \vspace{4pt}
    \small
    \renewcommand{\arraystretch}{1.35}%
    \begin{tabularx}{\linewidth}{@{}>{\color{fhred}\sffamily\bfseries}l@{\hspace{1.2em}}X@{}}
      \fh@row{\fh@lbl@course}{\fh@course}
      \fh@row{\fh@lbl@name}{\fh@name}
      \fh@row{\fh@lbl@date}{\fh@date}
    \end{tabularx}
  \end{tcolorbox}
  \vspace{1em}%
}

% ----------------------------------------------------------------------------
%  Links / PDF metadata (links stay black, no coloured boxes)
% ----------------------------------------------------------------------------
\RequirePackage[hidelinks]{hyperref}
\AtBeginDocument{\hypersetup{pdftitle={\fh@title},pdfauthor={\fh@name}}}

\endinput