"""Enhanced Streamlit dashboard for resume screening results with ML integration."""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import json
import os
from config import OUTPUT_DIR, MODELS_DIR
import numpy as np

# Set page configuration
st.set_page_config(
    page_title="Salesforce Resume Screening Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        text-align: center;
        padding: 1rem 0;
        background: linear-gradient(90deg, #1f77b4, #ff7f0e);
        color: white;
        border-radius: 10px;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        border-left: 5px solid #1f77b4;
    }
    .top-candidate {
        background-color: #e8f4fd;
        padding: 0.5rem;
        border-radius: 5px;
        margin: 0.25rem 0;
        border-left: 3px solid #1f77b4;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    """Load results data with caching."""
    results_file = os.path.join(OUTPUT_DIR, 'complete_results.json')
    csv_file = os.path.join(OUTPUT_DIR, 'resume_analysis.csv')
    summary_file = os.path.join(OUTPUT_DIR, 'analysis_summary.json')
    
    # Check if files exist
    if not os.path.exists(results_file) or not os.path.exists(csv_file):
        return None, None, None
    
    # Load main results
    try:
        with open(results_file, 'r', encoding='utf-8') as f:
            results = json.load(f)
    except Exception as e:
        st.error(f"Error loading results: {e}")
        return None, None, None
    
    # Load CSV data
    try:
        df = pd.read_csv(csv_file)
    except Exception as e:
        st.error(f"Error loading CSV: {e}")
        return None, None, None
    
    # Load summary (optional)
    summary = None
    if os.path.exists(summary_file):
        try:
            with open(summary_file, 'r', encoding='utf-8') as f:
                summary = json.load(f)
        except Exception as e:
            st.warning(f"Could not load summary file: {e}")
    
    return results, df, summary

def create_wordcloud(skills_text):
    """Create word cloud from skills."""
    if not skills_text or not skills_text.strip():
        return None
    
    try:
        wordcloud = WordCloud(
            width=800, 
            height=400, 
            background_color='white',
            colormap='viridis',
            max_words=100
        ).generate(skills_text)
        
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.imshow(wordcloud, interpolation='bilinear')
        ax.axis('off')
        return fig
    except Exception as e:
        st.error(f"Error creating word cloud: {e}")
        return None

def create_score_radar_chart(df, candidates=None):
    """Create radar chart for score comparison."""
    if candidates is None:
        # Use top 5 candidates
        candidates = df.nlargest(5, 'overall_score')
    
    score_cols = ['tfidf_score', 'skills_score', 'experience_score', 
                  'certification_score', 'education_score']
    
    # Check if columns exist
    available_cols = [col for col in score_cols if col in df.columns]
    
    if not available_cols:
        return None
    
    fig = go.Figure()
    
    for idx, candidate in candidates.iterrows():
        scores = [candidate.get(col, 0) for col in available_cols]
        
        fig.add_trace(go.Scatterpolar(
            r=scores,
            theta=[col.replace('_score', '').title() for col in available_cols],
            fill='toself',
            name=candidate.get('name', 'Unknown')[:15],  # Limit name length
            line_color=px.colors.qualitative.Set1[len(fig.data) % len(px.colors.qualitative.Set1)]
        ))
    
    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 1]
            )),
        showlegend=True,
        title="Score Comparison - Top Candidates"
    )
    
    return fig

def display_candidate_card(candidate, rank):
    """Display a candidate card with key information."""
    with st.container():
        col1, col2, col3, col4 = st.columns([3, 2, 2, 2])
        
        with col1:
            st.markdown(f"**#{rank}. {candidate.get('name', 'Unknown')}**")
            st.text(f"📧 {candidate.get('email', 'Not found')}")
            
        with col2:
            st.metric("Experience", f"{candidate.get('experience_years', 0)} years")
            
        with col3:
            score = candidate.get('overall_score', 0)
            st.metric("Overall Score", f"{score:.3f}")
            
        with col4:
            relevance = candidate.get('relevance_class', 'Unknown')
            color = "🟢" if relevance == "Highly Relevant" else "🟡" if relevance == "Moderate" else "🔴"
            st.markdown(f"{color} {relevance}")

def main():
    # Header
    st.markdown("""
    <div class="main-header">
        <h1>📊 Salesforce Resume Screening Dashboard</h1>
        <p>AI-Powered Resume Analysis & Candidate Ranking System</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Load data
    with st.spinner("Loading data..."):
        results, df, summary = load_data()
    
    if results is None or df is None:
        st.error("❌ No data found. Please run the main processing script first.")
        st.info("💡 Run: `python main.py` in your terminal to process resumes")
        
        with st.expander("📋 Setup Instructions"):
            st.markdown("""
            1. **Install Dependencies**: `pip install -r requirements.txt`
            2. **Download NLP Models**: `python install_dependencies.py`
            3. **Generate Data**: `python data_generator.py` (optional - will auto-generate)
            4. **Run Analysis**: `python main.py`
            5. **View Dashboard**: `streamlit run dashboard.py`
            """)
        return
    
    # Sidebar filters
    st.sidebar.header("🔍 Filters & Controls")
    
    # Main filters
    relevance_options = ['All'] + list(df['relevance_class'].unique())
    selected_relevance = st.sidebar.selectbox("Relevance Level", relevance_options)
    
    exp_range = st.sidebar.slider(
        "Experience Range (years)", 
        0, int(df['experience_years'].max()), 
        (0, int(df['experience_years'].max()))
    )
    
    score_range = st.sidebar.slider(
        "Overall Score Range", 
        0.0, 1.0, 
        (0.0, 1.0),
        step=0.1
    )
    
    # ML filter (if available)
    has_ml_predictions = 'ml_prediction' in df.columns and not df['ml_prediction'].isna().all()
    
    if has_ml_predictions:
        ml_options = ['All'] + list(df['ml_prediction'].dropna().unique())
        selected_ml = st.sidebar.selectbox("ML Prediction", ml_options)
    else:
        selected_ml = 'All'
    
    # Location filter
    locations = ['All'] + sorted([loc for loc in df['location'].unique() if loc != 'Unknown'])
    selected_location = st.sidebar.selectbox("Location", locations)
    
    # Apply filters
    filtered_df = df.copy()
    
    if selected_relevance != 'All':
        filtered_df = filtered_df[filtered_df['relevance_class'] == selected_relevance]
    
    filtered_df = filtered_df[
        (filtered_df['experience_years'] >= exp_range[0]) & 
        (filtered_df['experience_years'] <= exp_range[1])
    ]
    
    filtered_df = filtered_df[
        (filtered_df['overall_score'] >= score_range[0]) & 
        (filtered_df['overall_score'] <= score_range[1])
    ]
    
    if has_ml_predictions and selected_ml != 'All':
        filtered_df = filtered_df[filtered_df['ml_prediction'] == selected_ml]
    
    if selected_location != 'All':
        filtered_df = filtered_df[filtered_df['location'] == selected_location]
    
    # Main metrics
    st.header("📈 Key Metrics")
    
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        st.metric("Total Resumes", len(df), help="Total resumes processed")
    
    with col2:
        highly_relevant = len(df[df['relevance_class'] == 'Highly Relevant'])
        st.metric("Highly Relevant", highly_relevant, 
                 delta=f"{(highly_relevant/len(df)*100):.1f}%")
    
    with col3:
        avg_score = df['overall_score'].mean()
        st.metric("Avg Score", f"{avg_score:.3f}")
    
    with col4:
        avg_exp = df['experience_years'].mean()
        st.metric("Avg Experience", f"{avg_exp:.1f} yrs")
    
    with col5:
        st.metric("Filtered Results", len(filtered_df),
                 delta=f"{len(filtered_df)-len(df)} from total")
    
    # ML Model Info (if available)
    if has_ml_predictions:
        st.info(f"🤖 ML Model predictions available! Showing both traditional and ML-based rankings.")
    
    # Top Candidates Section
    st.header("🏆 Top Candidates")
    
    # Ranking method selection
    ranking_methods = ["Overall Score (Traditional)", "Skills Score", "Experience Score"]
    if has_ml_predictions:
        ranking_methods.extend(["ML Confidence", "ML Highly Relevant Probability"])
    
    col1, col2 = st.columns([2, 1])
    with col1:
        ranking_method = st.selectbox("Ranking Method", ranking_methods)
    with col2:
        top_n = st.selectbox("Show Top N", [5, 10, 15, 20, 25], index=1)
    
    # Sort based on selected method
    if ranking_method == "Overall Score (Traditional)":
        sort_col = 'overall_score'
    elif ranking_method == "Skills Score":
        sort_col = 'skills_score'
    elif ranking_method == "Experience Score":
        sort_col = 'experience_score'
    elif ranking_method == "ML Confidence":
        sort_col = 'ml_confidence'
    elif ranking_method == "ML Highly Relevant Probability":
        sort_col = 'ml_prob_highly_relevant'
    
    if sort_col in filtered_df.columns:
        top_candidates = filtered_df.nlargest(top_n, sort_col)
    else:
        top_candidates = filtered_df.nlargest(top_n, 'overall_score')
        st.warning(f"Column {sort_col} not found, using overall_score instead")
    
    # Display top candidates
    for i, (_, candidate) in enumerate(top_candidates.iterrows(), 1):
        with st.expander(f"#{i}. {candidate.get('name', 'Unknown')} - Score: {candidate.get('overall_score', 0):.3f}"):
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.write("**Contact Information:**")
                st.write(f"📧 Email: {candidate.get('email', 'Not found')}")
                st.write(f"📱 Phone: {candidate.get('phone', 'Not found')}")
                st.write(f"📍 Location: {candidate.get('location', 'Unknown')}")
                
            with col2:
                st.write("**Experience & Skills:**")
                st.write(f"🎯 Experience: {candidate.get('experience_years', 0)} years")
                st.write(f"🛠️ Skills Count: {candidate.get('skills_count', 0)}")
                st.write(f"🎓 Education: {candidate.get('education', 'Not specified')}")
                
            with col3:
                st.write("**Scores:**")
                st.write(f"Overall: {candidate.get('overall_score', 0):.3f}")
                st.write(f"Skills: {candidate.get('skills_score', 0):.3f}")
                st.write(f"Experience: {candidate.get('experience_score', 0):.3f}")
                if has_ml_predictions:
                    st.write(f"ML Confidence: {candidate.get('ml_confidence', 0):.3f}")
            
            # Skills display
            skills = candidate.get('skills', '')
            if skills:
                st.write("**Key Skills:**")
                st.write(skills)

    # Analytics Section
    st.header("📊 Analytics & Insights")
    
    # Create tabs for different analytics
    tab1, tab2, tab3, tab4, tab5 = st.tabs(["📈 Distributions", "🎯 Skills Analysis", "🗺️ Geographic", "🤖 ML Insights", "📋 Detailed Data"])
    
    with tab1:
        col1, col2 = st.columns(2)
        
        with col1:
            # Relevance distribution
            st.subheader("Relevance Distribution")
            relevance_counts = filtered_df['relevance_class'].value_counts()
            
            fig_pie = px.pie(
                values=relevance_counts.values,
                names=relevance_counts.index,
                color_discrete_sequence=['#2E8B57', '#FFD700', '#DC143C'],
                title="Resume Relevance Classification"
            )
            st.plotly_chart(fig_pie, use_container_width=True)
            
        with col2:
            # Experience distribution
            st.subheader("Experience Distribution")
            
            # Create experience bins
            experience_bins = pd.cut(
                filtered_df['experience_years'], 
                bins=[-1, 2, 5, 10, float('inf')], 
                labels=['Junior (0-2)', 'Mid (2-5)', 'Senior (5-10)', 'Expert (10+)']
            )
            exp_counts = experience_bins.value_counts()
            
            fig_bar = px.bar(
                x=exp_counts.index,
                y=exp_counts.values,
                color=exp_counts.values,
                color_continuous_scale='viridis',
                title="Experience Level Distribution"
            )
            fig_bar.update_layout(xaxis_title="Experience Level", yaxis_title="Count")
            st.plotly_chart(fig_bar, use_container_width=True)
        
        # Score distribution
        st.subheader("Score Distribution")
        fig_hist = px.histogram(
            filtered_df, 
            x='overall_score', 
            nbins=20,
            title="Distribution of Overall Scores",
            color_discrete_sequence=['#1f77b4']
        )
        fig_hist.update_layout(xaxis_title="Overall Score", yaxis_title="Count")
        st.plotly_chart(fig_hist, use_container_width=True)
    
    with tab2:
        st.subheader("Skills Analysis")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Skills word cloud
            st.subheader("Skills Word Cloud")
            all_skills = ' '.join([
                skill for skills in filtered_df['skills'].dropna() 
                for skill in skills.split(', ') if skill.strip()
            ])
            
            if all_skills:
                fig_wc = create_wordcloud(all_skills)
                if fig_wc:
                    st.pyplot(fig_wc)
            else:
                st.info("No skills data available for word cloud")
        
        with col2:
            # Top skills
            st.subheader("Most Common Skills")
            skills_list = []
            for skills_str in filtered_df['skills'].dropna():
                skills_list.extend([skill.strip().lower() for skill in skills_str.split(', ') if skill.strip()])
            
            if skills_list:
                skills_counts = pd.Series(skills_list).value_counts().head(15)
                
                fig_skills = px.bar(
                    x=skills_counts.values,
                    y=skills_counts.index,
                    orientation='h',
                    title="Top 15 Skills",
                    color=skills_counts.values,
                    color_continuous_scale='plasma'
                )
                fig_skills.update_layout(yaxis={'categoryorder': 'total ascending'})
                st.plotly_chart(fig_skills, use_container_width=True)
        
        # Score breakdown radar chart
        st.subheader("Score Breakdown - Top 5 Candidates")
        radar_fig = create_score_radar_chart(filtered_df)
        if radar_fig:
            st.plotly_chart(radar_fig, use_container_width=True)
    
    with tab3:
        st.subheader("Geographic Distribution")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Location distribution
            location_counts = filtered_df[filtered_df['location'] != 'Unknown']['location'].value_counts().head(10)
            
            if not location_counts.empty:
                fig_loc = px.bar(
                    x=location_counts.values,
                    y=location_counts.index,
                    orientation='h',
                    title="Top Locations",
                    color=location_counts.values,
                    color_continuous_scale='blues'
                )
                fig_loc.update_layout(yaxis={'categoryorder': 'total ascending'})
                st.plotly_chart(fig_loc, use_container_width=True)
            else:
                st.info("No location data available")
        
        with col2:
            # Experience by location
            if not filtered_df[filtered_df['location'] != 'Unknown'].empty:
                avg_exp_by_location = filtered_df[filtered_df['location'] != 'Unknown'].groupby('location')['experience_years'].mean().head(10)
                
                fig_exp_loc = px.bar(
                    x=avg_exp_by_location.index,
                    y=avg_exp_by_location.values,
                    title="Average Experience by Location",
                    color=avg_exp_by_location.values,
                    color_continuous_scale='greens'
                )
                fig_exp_loc.update_layout(xaxis_title="Location", yaxis_title="Avg Experience (years)")
                st.plotly_chart(fig_exp_loc, use_container_width=True)
    
    with tab4:
        if has_ml_predictions:
            st.subheader("Machine Learning Insights")
            
            col1, col2 = st.columns(2)
            
            with col1:
                # ML prediction distribution
                ml_pred_counts = filtered_df['ml_prediction'].value_counts()
                
                fig_ml = px.pie(
                    values=ml_pred_counts.values,
                    names=ml_pred_counts.index,
                    title="ML Prediction Distribution"
                )
                st.plotly_chart(fig_ml, use_container_width=True)
            
            with col2:
                # Confidence distribution
                fig_conf = px.histogram(
                    filtered_df,
                    x='ml_confidence',
                    nbins=20,
                    title="ML Confidence Distribution"
                )
                st.plotly_chart(fig_conf, use_container_width=True)
            
            # Traditional vs ML comparison
            st.subheader("Traditional vs ML Scoring Comparison")
            
            # Create scatter plot
            fig_comparison = px.scatter(
                filtered_df,
                x='overall_score',
                y='ml_confidence',
                color='relevance_class',
                hover_data=['name', 'experience_years'],
                title="Traditional Score vs ML Confidence"
            )
            fig_comparison.update_layout(
                xaxis_title="Traditional Overall Score",
                yaxis_title="ML Confidence"
            )
            st.plotly_chart(fig_comparison, use_container_width=True)
            
        else:
            st.info("🤖 ML predictions not available. Run the main script with training labels to enable ML insights.")
    
    with tab5:
        st.subheader("Detailed Resume Data")
        
        # Search functionality
        search_term = st.text_input("🔍 Search by name, email, or skills:")
        
        if search_term:
            search_filtered = filtered_df[
                (filtered_df['name'].str.contains(search_term, case=False, na=False)) |
                (filtered_df['email'].str.contains(search_term, case=False, na=False)) |
                (filtered_df['skills'].str.contains(search_term, case=False, na=False))
            ]
        else:
            search_filtered = filtered_df
        
        # Column selection
        all_columns = list(search_filtered.columns)
        default_columns = [
            'name', 'email', 'phone', 'location', 'experience_years', 
            'overall_score', 'relevance_class', 'skills_count'
        ]
        
        # Add ML columns if available
        if has_ml_predictions:
            default_columns.extend(['ml_prediction', 'ml_confidence'])
        
        # Filter to available columns
        available_default = [col for col in default_columns if col in all_columns]
        
        selected_columns = st.multiselect(
            "Select columns to display:",
            all_columns,
            default=available_default
        )
        
        if selected_columns:
            display_df = search_filtered[selected_columns].round(3)
            st.dataframe(display_df, use_container_width=True)
        else:
            st.warning("Please select at least one column to display")
    
    # Download Section
    st.header("💾 Download Results")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        # Download filtered CSV
        csv_data = filtered_df.to_csv(index=False)
        st.download_button(
            label="📊 Download Filtered CSV",
            data=csv_data,
            file_name=f"filtered_resumes_{len(filtered_df)}_candidates.csv",
            mime="text/csv",
            help="Download currently filtered results as CSV"
        )
    
    with col2:
        # Download complete data
        if summary:
            summary_json = json.dumps(summary, indent=2)
            st.download_button(
                label="📄 Download Summary Report",
                data=summary_json,
                file_name="analysis_summary.json",
                mime="application/json",
                help="Download complete analysis summary"
            )
    
    with col3:
        # Download top candidates
        top_20 = filtered_df.nlargest(20, 'overall_score')
        top_csv = top_20.to_csv(index=False)
        st.download_button(
            label="🏆 Download Top 20",
            data=top_csv,
            file_name="top_20_candidates.csv",
            mime="text/csv",
            help="Download top 20 candidates"
        )
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666;'>
        <p>🚀 Salesforce Resume Screening System | Built with Streamlit & Scikit-learn</p>
        <p>💡 For support or customization, modify the configuration files and re-run the analysis.</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
