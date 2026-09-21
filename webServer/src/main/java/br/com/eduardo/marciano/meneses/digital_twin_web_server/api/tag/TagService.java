package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.tag;

import org.jspecify.annotations.NonNull;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.data.domain.Page;
import org.springframework.data.domain.Pageable;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;

@Service
public class TagService {

	@Autowired
	private TagRepository tagRepository;

	@Autowired
	private TagConverter tagConverter;

	@Transactional(readOnly = true)
	public Page<@NonNull TagResponse> findAll(Pageable pageable) {
		return this.tagRepository.findAll(pageable).map(this.tagConverter::toDTO);
	}
}
