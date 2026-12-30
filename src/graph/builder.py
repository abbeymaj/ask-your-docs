# Importing packages

"""
When you write builder.py, every call to the graph needs a session ID:


graph.invoke({"question": question}, {"configurable": {"session_id": session_id}})
In Streamlit, create the ID once with generate_session_id() and keep it in st.session_state. Otherwise each rerun starts a new conversation.
"""