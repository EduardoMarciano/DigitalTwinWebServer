package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.tag;

import jakarta.persistence.EntityNotFoundException;

import org.jspecify.annotations.NonNull;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.data.domain.Page;
import org.springframework.data.domain.Pageable;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;

import java.util.HashSet;
import java.util.List;
import java.util.Objects;
import java.util.Set;
import java.util.stream.Collectors;

@Service
public class TagService {

	@Autowired
	private TagRepository tagRepository;

	@Autowired
	private TagConverter tagConverter;

	@Transactional
	public TagResponse create(TagRequest request) {
		Tag tag = this.tagConverter.toEntity(request);
		return this.tagConverter.toDTO(this.tagRepository.save(tag));
	}

	@Transactional(readOnly = true)
	public Page<@NonNull TagResponse> findAll(Pageable pageable) {
		return this.tagRepository.findAll(pageable).map(this.tagConverter::toDTO);
	}

	@Transactional
	public TagResponse update(Long id, TagRequest request) {
		Tag tag = this.tagRepository.findById(id).orElseThrow(
				() -> new EntityNotFoundException("Tag not found: " + id));
		if (request.name() != null) {
			tag.setName(request.name());
		}
		return this.tagConverter.toDTO(this.tagRepository.save(tag));
	}

	@Transactional(readOnly = true)
	public Set<Tag> findEntitiesByRequestTags(Set<TagRequest> requestTags) {
		Set<Long> ids = requestTags.stream()
				.filter(Objects::nonNull)
				.map(TagRequest::id)
				.filter(Objects::nonNull)
				.collect(Collectors.toSet());
		List<Tag> tags = this.tagRepository.findAllById(ids);
		if (tags.size() != ids.size()) {
			throw new EntityNotFoundException("One or more tags was not found.");
		}
		return new HashSet<>(tags);
	}
}
