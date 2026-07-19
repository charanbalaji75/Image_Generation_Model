import React, { useState, useRef, useEffect } from 'react';
import { ChevronLeft, ChevronRight } from 'lucide-react';

export default function Slider({ original, generated, label = "Generated" }) {
  const [sliderPosition, setSliderPosition] = useState(50);
  const [isDragging, setIsDragging] = useState(false);
  const containerRef = useRef(null);

  const handleMove = (clientX) => {
    if (!containerRef.current) return;
    const rect = containerRef.current.getBoundingClientRect();
    const x = clientX - rect.left;
    const position = Math.max(0, Math.min(100, (x / rect.width) * 100));
    setSliderPosition(position);
  };

  const handleTouchMove = (e) => {
    if (!isDragging) return;
    handleMove(e.touches[0].clientX);
  };

  const handleMouseMove = (e) => {
    if (!isDragging) return;
    handleMove(e.clientX);
  };

  useEffect(() => {
    const handleMouseUp = () => setIsDragging(false);
    if (isDragging) {
      window.addEventListener('mouseup', handleMouseUp);
      window.addEventListener('mousemove', handleMouseMove);
      window.addEventListener('touchend', handleMouseUp);
      window.addEventListener('touchmove', handleTouchMove);
    }
    return () => {
      window.removeEventListener('mouseup', handleMouseUp);
      window.removeEventListener('mousemove', handleMouseMove);
      window.removeEventListener('touchend', handleMouseUp);
      window.removeEventListener('touchmove', handleTouchMove);
    };
  }, [isDragging]);

  return (
    <div 
      ref={containerRef}
      className="comparison-slider-container relative w-full aspect-square rounded-xl overflow-hidden border border-slate-700/50 shadow-2xl bg-slate-900/60"
      onMouseDown={() => setIsDragging(true)}
      onTouchStart={() => setIsDragging(true)}
    >
      {/* Background (Generated Face) */}
      <img 
        src={generated} 
        alt={label} 
        className="absolute inset-0 w-full h-full object-cover select-none pointer-events-none" 
      />
      <div className="absolute bottom-4 right-4 bg-cyan-600/90 text-white text-xs font-semibold px-2 py-1 rounded shadow-lg backdrop-blur">
        {label.toUpperCase()}
      </div>

      {/* Foreground (Original Aligned Face) */}
      <div 
        className="absolute inset-0 select-none pointer-events-none overflow-hidden"
        style={{ clipPath: `polygon(0 0, ${sliderPosition}% 0, ${sliderPosition}% 100%, 0 100%)` }}
      >
        <img 
          src={original} 
          alt="Original" 
          className="absolute inset-0 w-full h-full object-cover" 
        />
        <div className="absolute bottom-4 left-4 bg-slate-800/95 text-slate-200 text-xs font-semibold px-2 py-1 rounded shadow-lg backdrop-blur border border-slate-700/30">
          ORIGINAL
        </div>
      </div>

      {/* Dragging Handle */}
      <div 
        className="comparison-slider-handle"
        style={{ left: `${sliderPosition}%` }}
      >
        <div className="comparison-slider-button">
          <ChevronLeft className="w-4 h-4 mr-[-6px]" />
          <ChevronRight className="w-4 h-4 ml-[-6px]" />
        </div>
      </div>
    </div>
  );
}
