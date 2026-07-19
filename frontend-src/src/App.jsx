import React, { useState } from 'react';
import { 
  Zap, Calendar, FolderOpen, BarChart2, Sun, Moon, Database, Award
} from 'lucide-react';
import Dashboard from './components/Dashboard';
import History from './components/History';
import Gallery from './components/Gallery';
import Stats from './components/Stats';

export default function App() {
  const [currentTab, setCurrentTab] = useState('dashboard'); // 'dashboard' | 'history' | 'gallery' | 'stats'
  const [darkMode, setDarkMode] = useState(true);

  const toggleDarkMode = () => {
    setDarkMode(!darkMode);
    document.documentElement.classList.toggle('dark');
  };

  return (
    <div className={`min-h-screen pb-12 transition-colors duration-300 ${darkMode ? 'bg-[#06070a] text-slate-200' : 'bg-slate-50 text-slate-800'}`}>
      
      {/* Top Navigation Bar */}
      <header className={`sticky top-0 z-50 border-b backdrop-blur-md transition-colors duration-300 ${darkMode ? 'bg-[#06070a]/75 border-slate-800/80' : 'bg-white/75 border-slate-200'}`}>
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between">
          <div className="flex items-center gap-3 select-none">
            <div className="p-2 bg-gradient-to-tr from-cyan-600 to-indigo-600 rounded-xl text-white shadow-lg shadow-cyan-500/20">
              <Award className="w-5 h-5" />
            </div>
            <div>
              <h1 className="text-sm font-extrabold tracking-tight bg-gradient-to-r from-cyan-400 to-indigo-400 bg-clip-text text-transparent">SYNTHETIC FACE GEN</h1>
              <p className="text-[10px] text-slate-500 font-mono tracking-wider font-semibold">FER Augmentation Platform</p>
            </div>
          </div>

          <div className="flex items-center gap-6">
            <nav className="hidden md:flex items-center gap-1">
              <button 
                onClick={() => setCurrentTab('dashboard')}
                className={`py-1.5 px-3 rounded-lg text-xs font-semibold flex items-center gap-1.5 transition ${
                  currentTab === 'dashboard' 
                    ? (darkMode ? 'bg-cyan-500/10 text-cyan-400 border border-cyan-500/20' : 'bg-slate-200/80 text-slate-900 border border-slate-300/30') 
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                <Zap className="w-3.5 h-3.5" />
                Synthesizer
              </button>
              <button 
                onClick={() => setCurrentTab('history')}
                className={`py-1.5 px-3 rounded-lg text-xs font-semibold flex items-center gap-1.5 transition ${
                  currentTab === 'history' 
                    ? (darkMode ? 'bg-cyan-500/10 text-cyan-400 border border-cyan-500/20' : 'bg-slate-200/80 text-slate-900 border border-slate-300/30') 
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                <Calendar className="w-3.5 h-3.5" />
                History
              </button>
              <button 
                onClick={() => setCurrentTab('gallery')}
                className={`py-1.5 px-3 rounded-lg text-xs font-semibold flex items-center gap-1.5 transition ${
                  currentTab === 'gallery' 
                    ? (darkMode ? 'bg-cyan-500/10 text-cyan-400 border border-cyan-500/20' : 'bg-slate-200/80 text-slate-900 border border-slate-300/30') 
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                <FolderOpen className="w-3.5 h-3.5" />
                Explorer
              </button>
              <button 
                onClick={() => setCurrentTab('stats')}
                className={`py-1.5 px-3 rounded-lg text-xs font-semibold flex items-center gap-1.5 transition ${
                  currentTab === 'stats' 
                    ? (darkMode ? 'bg-cyan-500/10 text-cyan-400 border border-cyan-500/20' : 'bg-slate-200/80 text-slate-900 border border-slate-300/30') 
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                <BarChart2 className="w-3.5 h-3.5" />
                Statistics
              </button>
            </nav>

            {/* Dark Mode toggle */}
            <button 
              onClick={toggleDarkMode}
              className={`p-2 rounded-lg border transition ${darkMode ? 'bg-slate-900 border-slate-800 text-yellow-400' : 'bg-slate-100 border-slate-300 text-indigo-600'}`}
            >
              {darkMode ? <Sun className="w-4 h-4" /> : <Moon className="w-4 h-4" />}
            </button>
          </div>
        </div>
      </header>

      {/* Main Workspace Body */}
      <main className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 mt-8">
        
        {/* Navigation Tabs for Mobile View */}
        <div className="md:hidden flex bg-slate-900/60 p-1 rounded-xl mb-6 border border-slate-800">
          <button 
            onClick={() => setCurrentTab('dashboard')}
            className={`flex-1 py-2 px-1 text-center rounded-lg text-[10px] font-bold uppercase tracking-wider flex flex-col items-center gap-1 transition ${currentTab === 'dashboard' ? 'bg-cyan-500/10 text-cyan-400' : 'text-slate-400'}`}
          >
            <Zap className="w-4 h-4" />
            Synth
          </button>
          <button 
            onClick={() => setCurrentTab('history')}
            className={`flex-1 py-2 px-1 text-center rounded-lg text-[10px] font-bold uppercase tracking-wider flex flex-col items-center gap-1 transition ${currentTab === 'history' ? 'bg-cyan-500/10 text-cyan-400' : 'text-slate-400'}`}
          >
            <Calendar className="w-4 h-4" />
            History
          </button>
          <button 
            onClick={() => setCurrentTab('gallery')}
            className={`flex-1 py-2 px-1 text-center rounded-lg text-[10px] font-bold uppercase tracking-wider flex flex-col items-center gap-1 transition ${currentTab === 'gallery' ? 'bg-cyan-500/10 text-cyan-400' : 'text-slate-400'}`}
          >
            <FolderOpen className="w-4 h-4" />
            Explore
          </button>
          <button 
            onClick={() => setCurrentTab('stats')}
            className={`flex-1 py-2 px-1 text-center rounded-lg text-[10px] font-bold uppercase tracking-wider flex flex-col items-center gap-1 transition ${currentTab === 'stats' ? 'bg-cyan-500/10 text-cyan-400' : 'text-slate-400'}`}
          >
            <BarChart2 className="w-4 h-4" />
            Stats
          </button>
        </div>

        {/* Dynamic Panel rendering */}
        <div className="min-h-[500px]">
          {currentTab === 'dashboard' && <Dashboard onGenerateComplete={() => {}} />}
          {currentTab === 'history' && <History />}
          {currentTab === 'gallery' && <Gallery />}
          {currentTab === 'stats' && <Stats />}
        </div>
      </main>

      {/* Footer Branding */}
      <footer className="max-w-7xl mx-auto px-4 text-center mt-16 text-[10px] text-slate-500 select-none">
        <p>© 2026 Production-Grade Synthetic Expression Augmentations. Designed for FER Research Publications.</p>
      </footer>

    </div>
  );
}
