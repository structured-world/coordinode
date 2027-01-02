//! The memory an index definition holds, for the budget of whoever keeps one.

use coordinode_core::budget::table_bytes;

use super::{
    IndexDefinition, IndexDescriptor, IndexState, PartialFilter, SelectionPart, TextFieldConfig,
    TextIndexConfig,
};

impl IndexDefinition {
    /// Memory this definition holds: its own size plus everything it
    /// allocated.
    pub fn held_bytes(&self) -> u64 {
        let Self {
            id: _,
            generation: _,
            descriptor,
            selection,
        } = self;
        size_of::<Self>() as u64
            + allocated(descriptor)
            + (selection.capacity() * size_of::<SelectionPart>()) as u64
    }
}

/// What `descriptor` allocated beside its own place.
fn allocated(descriptor: &IndexDescriptor) -> u64 {
    let IndexDescriptor {
        name,
        description,
        label,
        properties,
        index_type: _,
        unique: _,
        sparse: _,
        multikey: _,
        filter,
        ttl_seconds: _,
        // Sizes and choices only: nothing of it is allocated.
        vector_config: _,
        text_config,
        state,
        online_during_build: _,
        layout: _,
        maintenance: _,
        owner,
    } = descriptor;
    let names = [name, description, owner];
    let reason = match state {
        IndexState::Failed { reason } => text(reason),
        IndexState::Building { .. } | IndexState::Ready => 0,
    };
    names.into_iter().flatten().map(text).sum::<u64>()
        + text(label)
        + (properties.capacity() * size_of::<String>()) as u64
        + properties.iter().map(text).sum::<u64>()
        + filter.as_ref().map_or(0, PartialFilter::allocated_bytes)
        + text_config.as_ref().map_or(0, analyzers)
        + reason
}

/// What `config` allocated beside its own place.
fn analyzers(config: &TextIndexConfig) -> u64 {
    let TextIndexConfig {
        fields,
        default_language,
        language_override_property,
    } = config;
    let named = |(field, TextFieldConfig { analyzer }): (&String, &TextFieldConfig)| {
        text(field) + text(analyzer)
    };
    table_bytes::<(String, TextFieldConfig)>(fields.capacity())
        + fields.iter().map(named).sum::<u64>()
        + text(default_language)
        + text(language_override_property)
}

/// The bytes a string allocated.
fn text(text: &String) -> u64 {
    text.capacity() as u64
}
